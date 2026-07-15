import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.data_processing import (
    DEFAULT_SEED_VIG_ROOT,
    LABEL_MODE_CHOICES,
    SeedVIGFeatureSequenceDataset,
    SyntheticSeedVIGSequenceDataset,
    label_mode_num_classes,
    perclos_to_class,
)
from model.flexible_network import (
    EEG_ENCODER_CHOICES,
    FUSION_MODE_CHOICES,
    TEMPORAL_MODEL_CHOICES,
    ExtensibleHMSTENet,
)
from model.training_utils import (
    LOSS_MODE_WEIGHTS,
    apply_auxiliary_modality_dropout,
    multitask_loss,
    resolve_loss_weights,
)


SUPPORTED_MODALITIES = ("eeg", "eog")


def parse_modalities(value):
    if isinstance(value, str):
        names = tuple(name.strip().lower() for name in value.split(",") if name.strip())
    else:
        names = tuple(str(name).strip().lower() for name in value if str(name).strip())
    if not names:
        raise ValueError("at least one modality must be enabled")
    invalid = [name for name in names if name not in SUPPORTED_MODALITIES]
    if invalid:
        raise ValueError(f"unsupported modalities: {invalid}; supported: {SUPPORTED_MODALITIES}")
    deduplicated = []
    for name in SUPPORTED_MODALITIES:
        if name in names:
            deduplicated.append(name)
    return tuple(deduplicated)


def _move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    return value


def _select_batch_modalities(batch, enabled_modalities):
    enabled_modalities = parse_modalities(enabled_modalities)
    selected = {
        key: value
        for key, value in batch.items()
        if key not in ("modalities", "modality_mask")
    }
    selected["modalities"] = {
        name: batch["modalities"][name]
        for name in enabled_modalities
        if name in batch["modalities"]
    }
    selected["modality_mask"] = {
        name: batch["modality_mask"][name]
        for name in enabled_modalities
        if name in batch["modality_mask"]
    }
    if not selected["modalities"]:
        raise ValueError(f"none of the enabled modalities are available: {enabled_modalities}")
    return selected


def _format_loss_weights(loss_mode):
    return ",".join(str(value) for value in resolve_loss_weights(loss_mode))


def _temporal_transformer_enabled(temporal_layers, temporal_model="transformer"):
    return temporal_layers > 0 and temporal_model == "transformer"


def _make_run_dir(run_dir, data_mode):
    if run_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = PROJECT_ROOT / "runs" / f"{data_mode}_{timestamp}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_epoch_logs(run_dir, row, write_header):
    csv_path = run_dir / "metrics.csv"
    jsonl_path = run_dir / "metrics.jsonl"
    fieldnames = list(row.keys())
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _create_tensorboard_writer(run_dir, enabled):
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError(
            "TensorBoard logging requires `tensorboard`. Install it with "
            "`python -m pip install tensorboard`."
        ) from exc
    return SummaryWriter(log_dir=str(run_dir))


def _safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _classification_metrics(predictions, targets, num_classes=3):
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for target, prediction in zip(targets.tolist(), predictions.tolist()):
        confusion[int(target), int(prediction)] += 1

    total = int(confusion.sum().item())
    correct = int(torch.diag(confusion).sum().item())
    accuracy = _safe_divide(correct, total)

    row_totals = confusion.sum(dim=1).float()
    column_totals = confusion.sum(dim=0).float()
    expected_accuracy = 0.0
    if total > 0:
        expected_accuracy = float(torch.sum(row_totals * column_totals).item()) / float(total * total)
    if expected_accuracy == 1.0:
        cohen_kappa = 0.0
    else:
        cohen_kappa = _safe_divide(accuracy - expected_accuracy, 1.0 - expected_accuracy)

    precisions = []
    recalls = []
    f1_scores = []
    for class_index in range(num_classes):
        true_positive = int(confusion[class_index, class_index].item())
        false_positive = int(confusion[:, class_index].sum().item()) - true_positive
        false_negative = int(confusion[class_index, :].sum().item()) - true_positive
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(_safe_divide(2.0 * precision * recall, precision + recall))

    metrics = {
        "accuracy": accuracy,
        "macro_f1": sum(f1_scores) / num_classes,
        "balanced_accuracy": sum(recalls) / num_classes,
        "cohen_kappa": cohen_kappa,
        "confusion_matrix": confusion.tolist(),
    }
    for class_index in range(num_classes):
        metrics[f"class_{class_index}_precision"] = precisions[class_index]
        metrics[f"class_{class_index}_recall"] = recalls[class_index]
        metrics[f"class_{class_index}_f1"] = f1_scores[class_index]
    return metrics


def _regression_metrics(predictions, targets):
    errors = predictions - targets
    mae = torch.mean(torch.abs(errors)).item()
    rmse = math.sqrt(torch.mean(errors * errors).item())

    centered_predictions = predictions - predictions.mean()
    centered_targets = targets - targets.mean()
    denominator = torch.linalg.vector_norm(centered_predictions) * torch.linalg.vector_norm(centered_targets)
    if denominator.item() == 0.0:
        pearson = 0.0
    else:
        pearson = torch.sum(centered_predictions * centered_targets).item() / denominator.item()

    return {
        "mae": mae,
        "rmse": rmse,
        "pearson": pearson,
    }


def _evaluate(
    model,
    loader,
    device,
    enabled_modalities,
    loss_mode,
    pearson_weight=0.0,
    max_batches=None,
    metric_prefix="test",
    num_classes=None,
    label_mode="three_class",
):
    was_training = model.training
    model.eval()

    totals = {
        "loss": 0.0,
        "classification": 0.0,
        "ordinal": 0.0,
        "regression": 0.0,
        "pearson_loss": 0.0,
    }
    class_predictions = []
    class_targets = []
    perclos_predictions = []
    perclos_targets = []
    steps = 0

    with torch.no_grad():
        for batch in loader:
            batch = _select_batch_modalities(batch, enabled_modalities)
            batch = _move_to_device(batch, device)
            outputs = model(batch["modalities"], modality_mask=batch["modality_mask"])
            if num_classes is None:
                num_classes = int(outputs["class_logits"].shape[-1])
            loss, components = multitask_loss(
                outputs,
                batch["targets"],
                loss_mode=loss_mode,
                pearson_weight=pearson_weight,
            )

            totals["loss"] += float(loss.detach().cpu())
            for name, value in components.items():
                totals[name] += float(value.cpu())

            perclos_target = batch["targets"]["perclos"].float()
            if perclos_target.ndim > 1:
                perclos_target = perclos_target[:, -1]
            perclos_prediction = outputs["perclos"].squeeze(-1)

            if loss_mode == "regression":
                class_prediction = perclos_to_class(
                    perclos_prediction.detach().cpu(),
                    label_mode=label_mode,
                )
            else:
                class_prediction = outputs["class_logits"].argmax(dim=1).detach().cpu()
            class_predictions.append(class_prediction)
            class_targets.append(batch["targets"]["class"].long().detach().cpu())

            perclos_predictions.append(perclos_prediction.detach().cpu())
            perclos_targets.append(perclos_target.detach().cpu())

            steps += 1
            if max_batches is not None and steps >= max_batches:
                break

    if was_training:
        model.train()
    if steps == 0:
        raise RuntimeError("evaluation produced no batches")

    averaged = {name: value / steps for name, value in totals.items()}
    classification = _classification_metrics(
        torch.cat(class_predictions),
        torch.cat(class_targets),
        num_classes=num_classes,
    )
    regression = _regression_metrics(
        torch.cat(perclos_predictions),
        torch.cat(perclos_targets),
    )

    return {
        f"{metric_prefix}_loss": averaged["loss"],
        f"{metric_prefix}_classification": averaged["classification"],
        f"{metric_prefix}_ordinal": averaged["ordinal"],
        f"{metric_prefix}_regression": averaged["regression"],
        f"{metric_prefix}_pearson_loss": averaged["pearson_loss"],
        f"{metric_prefix}_accuracy": classification["accuracy"],
        f"{metric_prefix}_macro_f1": classification["macro_f1"],
        f"{metric_prefix}_balanced_accuracy": classification["balanced_accuracy"],
        f"{metric_prefix}_cohen_kappa": classification["cohen_kappa"],
        **{
            f"{metric_prefix}_{name}": value
            for name, value in classification.items()
            if name.startswith("class_")
        },
        f"{metric_prefix}_mae": regression["mae"],
        f"{metric_prefix}_rmse": regression["rmse"],
        f"{metric_prefix}_pearson": regression["pearson"],
        f"{metric_prefix}_confusion_matrix": json.dumps(classification["confusion_matrix"]),
        f"{metric_prefix}_steps": steps,
    }


def _run_training_loop(
    dataset,
    eval_dataset=None,
    validation_dataset=None,
    test_dataset=None,
    data_mode="synthetic",
    epochs=1,
    sequence_length=8,
    batch_size=4,
    embedding_dim=64,
    attention_heads=4,
    temporal_layers=1,
    learning_rate=1e-3,
    eog_dropout=0.2,
    seed=0,
    device="cpu",
    max_batches=None,
    eval_max_batches=None,
    run_dir=None,
    tensorboard=False,
    early_stopping_patience=None,
    early_stopping_min_delta=0.0,
    enabled_modalities=("eeg", "eog"),
    loss_mode="full",
    pearson_weight=0.0,
    eeg_encoder="mlp",
    temporal_model="transformer",
    fusion_mode="weighted_sum",
    label_mode="three_class",
    num_classes=3,
):
    torch.manual_seed(seed)
    enabled_modalities = parse_modalities(enabled_modalities)
    resolve_loss_weights(loss_mode)
    if temporal_layers < 0:
        raise ValueError("temporal_layers must be greater than or equal to 0")
    device = torch.device(device)
    run_dir = _make_run_dir(run_dir, data_mode)
    writer = _create_tensorboard_writer(run_dir, tensorboard)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    if validation_dataset is None and eval_dataset is not None:
        validation_dataset = eval_dataset
    validation_loader = None
    if validation_dataset is not None:
        validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model = ExtensibleHMSTENet(
        eeg_channels=21,
        eeg_freq_bins=25,
        eog_features=36,
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        temporal_layers=temporal_layers,
        attention_heads=attention_heads,
        eeg_encoder=eeg_encoder,
        temporal_model=temporal_model,
        fusion_mode=fusion_mode,
        num_classes=num_classes,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    total_steps = 0
    best_loss = None
    best_epoch = None
    best_model_path = run_dir / "best_model.pt"
    epochs_without_improvement = 0
    stopped_early = False
    last_metrics = None
    model.train()
    for epoch in range(epochs):
        totals = {
            "loss": 0.0,
            "classification": 0.0,
            "ordinal": 0.0,
            "regression": 0.0,
            "pearson_loss": 0.0,
        }
        epoch_steps = 0
        for batch in loader:
            batch = _select_batch_modalities(batch, enabled_modalities)
            if len(enabled_modalities) > 1:
                batch = apply_auxiliary_modality_dropout(batch, drop_probability=eog_dropout)
            batch = _move_to_device(batch, device)

            outputs = model(batch["modalities"], modality_mask=batch["modality_mask"])
            loss, components = multitask_loss(
                outputs,
                batch["targets"],
                loss_mode=loss_mode,
                pearson_weight=pearson_weight,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            totals["loss"] += float(loss.detach().cpu())
            for name, value in components.items():
                totals[name] += float(value.cpu())
            epoch_steps += 1
            total_steps += 1
            if max_batches is not None and epoch_steps >= max_batches:
                break

        if epoch_steps == 0:
            raise RuntimeError("training produced no batches")

        epoch_metrics = {name: value / epoch_steps for name, value in totals.items()}
        validation_metrics = {}
        if validation_loader is not None:
            validation_metrics = _evaluate(
                model,
                validation_loader,
                device,
                enabled_modalities=enabled_modalities,
                loss_mode=loss_mode,
                pearson_weight=pearson_weight,
                max_batches=eval_max_batches,
                metric_prefix="val",
                num_classes=num_classes,
                label_mode=label_mode,
            )

        monitor_name = "val_loss" if validation_metrics else "loss"
        monitor_loss = validation_metrics.get("val_loss", epoch_metrics["loss"])
        if best_loss is None or monitor_loss < best_loss - early_stopping_min_delta:
            best_loss = monitor_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            improved = True
        else:
            epochs_without_improvement += 1
            improved = False

        if early_stopping_patience is not None and epochs_without_improvement > early_stopping_patience:
            stopped_early = True

        row = {
            "epoch": epoch + 1,
            "loss": epoch_metrics["loss"],
            "classification": epoch_metrics["classification"],
            "ordinal": epoch_metrics["ordinal"],
            "regression": epoch_metrics["regression"],
            "pearson_loss": epoch_metrics["pearson_loss"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "steps": epoch_steps,
            "best_loss": best_loss,
            "improved": improved,
            "stopped_early": stopped_early,
        }
        row.update(validation_metrics)
        row["best_epoch"] = best_epoch
        row["selection_metric"] = monitor_name
        row["modalities"] = ",".join(enabled_modalities)
        row["loss_mode"] = loss_mode
        row["loss_weights"] = _format_loss_weights(loss_mode)
        row["pearson_loss_weight"] = pearson_weight
        row["temporal_layers"] = temporal_layers
        row["temporal_transformer_enabled"] = _temporal_transformer_enabled(
            temporal_layers,
            temporal_model,
        )
        row["temporal_model"] = temporal_model
        row["eeg_encoder"] = eeg_encoder
        row["fusion_mode"] = fusion_mode
        row["label_mode"] = label_mode
        row["num_classes"] = num_classes
        if improved:
            torch.save(
                {
                    "epoch": best_epoch,
                    "selection_metric": monitor_name,
                    "monitor_loss": best_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metrics": row,
                },
                best_model_path,
            )
        _write_epoch_logs(run_dir, row, write_header=(epoch == 0))
        if writer is not None:
            writer.add_scalar("Loss/train", epoch_metrics["loss"], epoch + 1)
            writer.add_scalar("Loss/classification", epoch_metrics["classification"], epoch + 1)
            writer.add_scalar("Loss/ordinal", epoch_metrics["ordinal"], epoch + 1)
            writer.add_scalar("Loss/regression", epoch_metrics["regression"], epoch + 1)
            writer.add_scalar("Loss/pearson", epoch_metrics["pearson_loss"], epoch + 1)
            writer.add_scalar("LearningRate", optimizer.param_groups[0]["lr"], epoch + 1)
            writer.add_scalar("EarlyStopping/best_loss", best_loss, epoch + 1)
            writer.add_scalar("EarlyStopping/epochs_without_improvement", epochs_without_improvement, epoch + 1)
            for metric_name, metric_value in validation_metrics.items():
                if isinstance(metric_value, (int, float)):
                    if metric_name.startswith("val_"):
                        tag_name = metric_name.replace("val_", "")
                        writer.add_scalar(f"Val/{tag_name}", metric_value, epoch + 1)
            writer.flush()

        last_metrics = dict(epoch_metrics)
        last_metrics.update(validation_metrics)
        if stopped_early:
            break

    if writer is not None:
        writer.close()
    if last_metrics is None:
        raise RuntimeError("training produced no batches")
    if best_model_path.exists():
        try:
            checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if validation_loader is not None:
            last_metrics.update(
                _evaluate(
                    model,
                    validation_loader,
                    device,
                    enabled_modalities=enabled_modalities,
                    loss_mode=loss_mode,
                    pearson_weight=pearson_weight,
                    max_batches=eval_max_batches,
                    metric_prefix="val",
                    num_classes=num_classes,
                    label_mode=label_mode,
                )
            )
        if test_loader is not None:
            last_metrics.update(
                _evaluate(
                    model,
                    test_loader,
                    device,
                    enabled_modalities=enabled_modalities,
                    loss_mode=loss_mode,
                    pearson_weight=pearson_weight,
                    max_batches=eval_max_batches,
                    metric_prefix="test",
                    num_classes=num_classes,
                    label_mode=label_mode,
                )
            )
        best_epoch = int(checkpoint["epoch"])
    last_metrics.update(
        {
            "epochs_ran": epoch + 1,
            "steps": total_steps,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "best_model_path": str(best_model_path),
            "stopped_early": stopped_early,
            "run_dir": str(run_dir),
            "modalities": ",".join(enabled_modalities),
            "loss_mode": loss_mode,
            "loss_weights": _format_loss_weights(loss_mode),
            "pearson_loss_weight": pearson_weight,
            "temporal_layers": temporal_layers,
            "temporal_transformer_enabled": _temporal_transformer_enabled(
                temporal_layers,
                temporal_model,
            ),
            "temporal_model": temporal_model,
            "eeg_encoder": eeg_encoder,
            "fusion_mode": fusion_mode,
            "label_mode": label_mode,
            "num_classes": num_classes,
            "selection_metric": "val_loss" if validation_loader is not None else "loss",
        }
    )
    final_metrics_path = run_dir / "final_metrics.json"
    final_metrics_path.write_text(json.dumps(last_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return last_metrics


def run_placeholder_training(
    epochs=1,
    subjects=2,
    windows_per_subject=16,
    sequence_length=8,
    batch_size=4,
    embedding_dim=64,
    attention_heads=4,
    temporal_layers=1,
    learning_rate=1e-3,
    eog_dropout=0.2,
    seed=0,
    device="cpu",
    max_batches=None,
    run_dir=None,
    tensorboard=False,
    early_stopping_patience=None,
    early_stopping_min_delta=0.0,
    enabled_modalities=("eeg", "eog"),
    loss_mode="full",
    pearson_weight=0.0,
    eeg_encoder="mlp",
    temporal_model="transformer",
    fusion_mode="weighted_sum",
    label_mode="three_class",
):
    num_classes = label_mode_num_classes(label_mode)
    dataset = SyntheticSeedVIGSequenceDataset(
        subjects=subjects,
        windows_per_subject=windows_per_subject,
        sequence_length=sequence_length,
        seed=seed,
        label_mode=label_mode,
    )
    return _run_training_loop(
        dataset,
        data_mode="synthetic",
        epochs=epochs,
        sequence_length=sequence_length,
        batch_size=batch_size,
        embedding_dim=embedding_dim,
        attention_heads=attention_heads,
        temporal_layers=temporal_layers,
        learning_rate=learning_rate,
        eog_dropout=eog_dropout,
        seed=seed,
        device=device,
        max_batches=max_batches,
        eval_max_batches=None,
        run_dir=run_dir,
        tensorboard=tensorboard,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        enabled_modalities=enabled_modalities,
        loss_mode=loss_mode,
        pearson_weight=pearson_weight,
        eeg_encoder=eeg_encoder,
        temporal_model=temporal_model,
        fusion_mode=fusion_mode,
        label_mode=label_mode,
        num_classes=num_classes,
    )


def run_training(
    data_mode="synthetic",
    data_root=DEFAULT_SEED_VIG_ROOT,
    epochs=1,
    subjects=2,
    windows_per_subject=16,
    sequence_length=8,
    batch_size=4,
    embedding_dim=64,
    attention_heads=4,
    temporal_layers=1,
    learning_rate=1e-3,
    eog_dropout=0.2,
    seed=0,
    device="cpu",
    max_batches=None,
    eval_max_batches=None,
    split="train",
    validation_split="val",
    eval_split="test",
    split_strategy="within_experiment_5fold",
    fold=0,
    validation_fold=None,
    eeg_feature="de_LDS",
    eog_method="features_table_ica",
    run_dir=None,
    tensorboard=False,
    early_stopping_patience=None,
    early_stopping_min_delta=0.0,
    enabled_modalities=("eeg", "eog"),
    loss_mode="full",
    pearson_weight=0.0,
    eeg_encoder="mlp",
    temporal_model="transformer",
    fusion_mode="weighted_sum",
    label_mode="three_class",
):
    enabled_modalities = parse_modalities(enabled_modalities)
    resolve_loss_weights(loss_mode)
    num_classes = label_mode_num_classes(label_mode)
    if temporal_layers < 0:
        raise ValueError("temporal_layers must be greater than or equal to 0")
    if data_mode == "synthetic":
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=subjects,
            windows_per_subject=windows_per_subject,
            sequence_length=sequence_length,
            seed=seed,
            label_mode=label_mode,
        )
    elif data_mode == "seed_vig":
        dataset = SeedVIGFeatureSequenceDataset(
            root_path=data_root,
            sequence_length=sequence_length,
            eeg_feature=eeg_feature,
            eog_method=eog_method,
            split=split,
            split_strategy=split_strategy,
            fold=fold,
            validation_fold=validation_fold,
            label_mode=label_mode,
        )
        validation_dataset = None
        if validation_split is not None:
            validation_dataset = SeedVIGFeatureSequenceDataset(
                root_path=data_root,
                sequence_length=sequence_length,
                eeg_feature=eeg_feature,
                eog_method=eog_method,
                split=validation_split,
                split_strategy=split_strategy,
                fold=fold,
                validation_fold=validation_fold,
                label_mode=label_mode,
            )
        test_dataset = None
        if eval_split is not None:
            test_dataset = SeedVIGFeatureSequenceDataset(
                root_path=data_root,
                sequence_length=sequence_length,
                eeg_feature=eeg_feature,
                eog_method=eog_method,
                split=eval_split,
                split_strategy=split_strategy,
                fold=fold,
                validation_fold=validation_fold,
                label_mode=label_mode,
            )
    else:
        raise ValueError("data_mode must be `synthetic` or `seed_vig`")
    if data_mode == "synthetic":
        validation_dataset = None
        test_dataset = None

    return _run_training_loop(
        dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        data_mode=data_mode,
        epochs=epochs,
        sequence_length=sequence_length,
        batch_size=batch_size,
        embedding_dim=embedding_dim,
        attention_heads=attention_heads,
        temporal_layers=temporal_layers,
        learning_rate=learning_rate,
        eog_dropout=eog_dropout,
        seed=seed,
        device=device,
        max_batches=max_batches,
        eval_max_batches=eval_max_batches,
        run_dir=run_dir,
        tensorboard=tensorboard,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        enabled_modalities=enabled_modalities,
        loss_mode=loss_mode,
        pearson_weight=pearson_weight,
        eeg_encoder=eeg_encoder,
        temporal_model=temporal_model,
        fusion_mode=fusion_mode,
        label_mode=label_mode,
        num_classes=num_classes,
    )


def main():
    parser = argparse.ArgumentParser(description="Run SEED-VIG synthetic or real-data training.")
    parser.add_argument("--data-mode", choices=("synthetic", "seed_vig"), default="synthetic")
    parser.add_argument("--data-root", default=str(DEFAULT_SEED_VIG_ROOT))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--subjects", type=int, default=2)
    parser.add_argument("--windows-per-subject", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--temporal-layers", type=int, default=1)
    parser.add_argument("--eog-dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--eval-max-batches", type=int, default=None)
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="train")
    parser.add_argument("--validation-split", choices=("none", "all", "train", "val", "test"), default="val")
    parser.add_argument("--eval-split", choices=("none", "all", "train", "val", "test"), default="test")
    parser.add_argument(
        "--split-strategy",
        choices=("within_experiment_5fold", "group_subject"),
        default="within_experiment_5fold",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--validation-fold", type=int, default=None)
    parser.add_argument("--eeg-feature", default="de_LDS")
    parser.add_argument("--eog-method", default="features_table_ica")
    parser.add_argument("--modalities", default="eeg,eog")
    parser.add_argument("--loss-mode", choices=tuple(LOSS_MODE_WEIGHTS.keys()), default="full")
    parser.add_argument("--pearson-loss-weight", type=float, default=0.0)
    parser.add_argument("--eeg-encoder", choices=EEG_ENCODER_CHOICES, default="mlp")
    parser.add_argument("--temporal-model", choices=TEMPORAL_MODEL_CHOICES, default="transformer")
    parser.add_argument("--fusion-mode", choices=FUSION_MODE_CHOICES, default="weighted_sum")
    parser.add_argument("--label-mode", choices=LABEL_MODE_CHOICES, default="three_class")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    metrics = run_training(
        data_mode=args.data_mode,
        data_root=args.data_root,
        epochs=args.epochs,
        subjects=args.subjects,
        windows_per_subject=args.windows_per_subject,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        attention_heads=args.attention_heads,
        temporal_layers=args.temporal_layers,
        eog_dropout=args.eog_dropout,
        learning_rate=args.learning_rate,
        seed=args.seed,
        max_batches=args.max_batches,
        eval_max_batches=args.eval_max_batches,
        split=args.split,
        validation_split=None if args.validation_split == "none" else args.validation_split,
        eval_split=None if args.eval_split == "none" else args.eval_split,
        split_strategy=args.split_strategy,
        fold=args.fold,
        validation_fold=args.validation_fold,
        eeg_feature=args.eeg_feature,
        eog_method=args.eog_method,
        enabled_modalities=parse_modalities(args.modalities),
        loss_mode=args.loss_mode,
        pearson_weight=args.pearson_loss_weight,
        eeg_encoder=args.eeg_encoder,
        temporal_model=args.temporal_model,
        fusion_mode=args.fusion_mode,
        label_mode=args.label_mode,
        run_dir=args.run_dir,
        tensorboard=args.tensorboard,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        device=args.device,
    )
    for name, value in metrics.items():
        if isinstance(value, bool):
            print(f"{name}: {value}")
        elif isinstance(value, (int, float)):
            print(f"{name}: {value:.6f}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
