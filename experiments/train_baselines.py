import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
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
from experiments.train_placeholder import (
    _classification_metrics,
    _regression_metrics,
    parse_modalities,
)


SUPPORTED_BASELINES = ("svm", "random_forest", "ridge", "mlp", "gru", "delta_tcn")
SUPPORTED_TARGETS = ("classification", "regression")


def flatten_baseline_batch(batch, enabled_modalities=("eeg", "eog")):
    enabled_modalities = parse_modalities(enabled_modalities)
    features = []
    for name in enabled_modalities:
        if name not in batch["modalities"]:
            continue
        value = batch["modalities"][name].float()
        features.append(value.reshape(value.shape[0], -1))
    if not features:
        raise ValueError(f"none of the enabled modalities are available: {enabled_modalities}")

    class_targets = batch["targets"]["class"].long()
    perclos_targets = batch["targets"]["perclos"].float()
    if perclos_targets.ndim > 1:
        perclos_targets = perclos_targets[:, -1]
    return torch.cat(features, dim=1), class_targets, perclos_targets


def sequence_baseline_batch(batch, enabled_modalities=("eeg", "eog")):
    enabled_modalities = parse_modalities(enabled_modalities)
    features = []
    for name in enabled_modalities:
        if name not in batch["modalities"]:
            continue
        value = batch["modalities"][name].float()
        features.append(value.reshape(value.shape[0], value.shape[1], -1))
    if not features:
        raise ValueError(f"none of the enabled modalities are available: {enabled_modalities}")

    class_targets = batch["targets"]["class"].long()
    perclos_targets = batch["targets"]["perclos"].float()
    if perclos_targets.ndim > 1:
        perclos_targets = perclos_targets[:, -1]
    return torch.cat(features, dim=2), class_targets, perclos_targets


class MLPBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.1, num_classes=3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.regressor = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, features):
        hidden = self.backbone(features)
        return {
            "class_logits": self.classifier(hidden),
            "perclos": self.regressor(hidden),
        }


class GRUBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.1, num_classes=3):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.regressor = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, sequence):
        sequence = self.input_norm(sequence)
        output, _ = self.gru(sequence)
        hidden = self.dropout(output[:, -1])
        return {
            "class_logits": self.classifier(hidden),
            "perclos": self.regressor(hidden),
        }


class DeltaTCNBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.1, num_classes=3):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.projection = nn.Conv1d(input_dim * 3, hidden_dim, kernel_size=1)
        self.temporal = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)
        self.regressor = nn.Sequential(nn.Linear(hidden_dim * 2, 1), nn.Sigmoid())

    def forward(self, sequence):
        sequence = self.input_norm(sequence)
        previous = torch.cat([sequence[:, :1], sequence[:, :-1]], dim=1)
        next_values = torch.cat([sequence[:, 1:], sequence[:, -1:]], dim=1)
        sequence = torch.cat([sequence, sequence - previous, next_values - sequence], dim=-1)

        hidden = torch.relu(self.projection(sequence.transpose(1, 2)))
        hidden = hidden + torch.relu(self.temporal(hidden))
        pooled = torch.cat([hidden.mean(dim=-1), hidden[:, :, hidden.shape[-1] // 2]], dim=1)
        pooled = self.dropout(pooled)
        return {
            "class_logits": self.classifier(pooled),
            "perclos": self.regressor(pooled),
        }


def _make_dataset(
    data_mode,
    data_root,
    subjects,
    windows_per_subject,
    sequence_length,
    split,
    split_strategy,
    fold,
    validation_fold,
    seed,
    label_mode,
):
    if data_mode == "synthetic":
        return SyntheticSeedVIGSequenceDataset(
            subjects=subjects,
            windows_per_subject=windows_per_subject,
            sequence_length=sequence_length,
            seed=seed,
            label_mode=label_mode,
        )
    if data_mode == "seed_vig":
        return SeedVIGFeatureSequenceDataset(
            root_path=data_root,
            sequence_length=sequence_length,
            split=split,
            split_strategy=split_strategy,
            fold=fold,
            validation_fold=validation_fold,
            label_mode=label_mode,
        )
    raise ValueError("data_mode must be `synthetic` or `seed_vig`")


def _make_run_dir(run_dir, data_mode, model_name):
    if run_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = PROJECT_ROOT / "runs" / f"{data_mode}_{model_name}_{timestamp}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_metrics(run_dir, row):
    csv_path = run_dir / "metrics.csv"
    jsonl_path = run_dir / "metrics.jsonl"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _deep_loss(outputs, class_targets, perclos_targets, target="classification"):
    classification = F.cross_entropy(outputs["class_logits"], class_targets)
    regression = F.smooth_l1_loss(outputs["perclos"].squeeze(-1), perclos_targets)
    loss = regression if target == "regression" else classification + 0.5 * regression
    return loss, {
        "classification": classification.detach(),
        "regression": regression.detach(),
    }


def _evaluate_deep_model(
    model,
    loader,
    device,
    model_name,
    enabled_modalities,
    max_batches=None,
    num_classes=3,
    target="classification",
    label_mode="three_class",
):
    model.eval()
    totals = {"loss": 0.0, "classification": 0.0, "regression": 0.0}
    class_predictions = []
    class_targets_list = []
    perclos_predictions = []
    perclos_targets_list = []
    steps = 0

    with torch.no_grad():
        for batch in loader:
            if model_name in ("gru", "delta_tcn"):
                features, class_targets, perclos_targets = sequence_baseline_batch(batch, enabled_modalities)
            else:
                features, class_targets, perclos_targets = flatten_baseline_batch(batch, enabled_modalities)

            features = features.to(device)
            class_targets = class_targets.to(device)
            perclos_targets = perclos_targets.to(device)
            outputs = model(features)
            loss, components = _deep_loss(outputs, class_targets, perclos_targets, target=target)

            totals["loss"] += float(loss.detach().cpu())
            totals["classification"] += float(components["classification"].cpu())
            totals["regression"] += float(components["regression"].cpu())
            if target == "regression":
                class_prediction = perclos_to_class(
                    outputs["perclos"].squeeze(-1).detach().cpu(),
                    label_mode=label_mode,
                )
            else:
                class_prediction = outputs["class_logits"].argmax(dim=1).detach().cpu()
            class_predictions.append(class_prediction)
            class_targets_list.append(class_targets.detach().cpu())
            perclos_predictions.append(outputs["perclos"].squeeze(-1).detach().cpu())
            perclos_targets_list.append(perclos_targets.detach().cpu())

            steps += 1
            if max_batches is not None and steps >= max_batches:
                break

    if steps == 0:
        raise RuntimeError("evaluation produced no batches")

    classification = _classification_metrics(
        torch.cat(class_predictions),
        torch.cat(class_targets_list),
        num_classes=num_classes,
    )
    regression = _regression_metrics(torch.cat(perclos_predictions), torch.cat(perclos_targets_list))
    return {
        "test_loss": totals["loss"] / steps,
        "test_classification": totals["classification"] / steps,
        "test_regression": totals["regression"] / steps,
        "test_accuracy": classification["accuracy"],
        "test_macro_f1": classification["macro_f1"],
        "test_balanced_accuracy": classification["balanced_accuracy"],
        "test_cohen_kappa": classification["cohen_kappa"],
        **{
            f"test_{name}": value
            for name, value in classification.items()
            if name.startswith("class_")
        },
        "test_mae": regression["mae"],
        "test_rmse": regression["rmse"],
        "test_pearson": regression["pearson"],
        "test_confusion_matrix": json.dumps(classification["confusion_matrix"]),
        "test_steps": steps,
    }


def _infer_feature_dims(dataset, enabled_modalities):
    sample = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    flat_features, _, _ = flatten_baseline_batch(sample, enabled_modalities)
    sequence_features, _, _ = sequence_baseline_batch(sample, enabled_modalities)
    return flat_features.shape[1], sequence_features.shape[2]


def _run_deep_baseline(
    model_name,
    train_dataset,
    eval_dataset,
    enabled_modalities,
    epochs,
    batch_size,
    embedding_dim,
    learning_rate,
    seed,
    device,
    max_batches,
    eval_max_batches,
    run_dir,
    label_mode,
    num_classes,
    target,
):
    torch.manual_seed(seed)
    flat_dim, sequence_dim = _infer_feature_dims(train_dataset, enabled_modalities)
    if model_name == "mlp":
        model = MLPBaseline(flat_dim, hidden_dim=embedding_dim, num_classes=num_classes).to(device)
    elif model_name == "gru":
        model = GRUBaseline(sequence_dim, hidden_dim=embedding_dim, num_classes=num_classes).to(device)
    elif model_name == "delta_tcn":
        model = DeltaTCNBaseline(sequence_dim, hidden_dim=embedding_dim, num_classes=num_classes).to(device)
    else:
        raise ValueError(f"unsupported deep baseline: {model_name}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    total_steps = 0
    last_train = {}
    model.train()
    for epoch in range(epochs):
        totals = {"loss": 0.0, "classification": 0.0, "regression": 0.0}
        steps = 0
        for batch in train_loader:
            if model_name in ("gru", "delta_tcn"):
                features, class_targets, perclos_targets = sequence_baseline_batch(batch, enabled_modalities)
            else:
                features, class_targets, perclos_targets = flatten_baseline_batch(batch, enabled_modalities)

            features = features.to(device)
            class_targets = class_targets.to(device)
            perclos_targets = perclos_targets.to(device)
            outputs = model(features)
            loss, components = _deep_loss(outputs, class_targets, perclos_targets, target=target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            totals["loss"] += float(loss.detach().cpu())
            totals["classification"] += float(components["classification"].cpu())
            totals["regression"] += float(components["regression"].cpu())
            steps += 1
            total_steps += 1
            if max_batches is not None and steps >= max_batches:
                break

        if steps == 0:
            raise RuntimeError("training produced no batches")
        last_train = {
            "loss": totals["loss"] / steps,
            "classification": totals["classification"] / steps,
            "regression": totals["regression"] / steps,
        }

    eval_metrics = _evaluate_deep_model(
        model,
        eval_loader,
        device,
        model_name=model_name,
        enabled_modalities=enabled_modalities,
        max_batches=eval_max_batches,
        num_classes=num_classes,
        target=target,
        label_mode=label_mode,
    )
    metrics = {
        **last_train,
        **eval_metrics,
        "epochs_ran": epochs,
        "steps": total_steps,
        "best_epoch": epochs,
        "baseline_model": model_name,
        "baseline_target": target,
        "modalities": ",".join(enabled_modalities),
        "label_mode": label_mode,
        "num_classes": num_classes,
        "run_dir": str(run_dir),
    }
    _write_metrics(run_dir, metrics)
    return metrics


def _collect_flat_dataset(dataset, enabled_modalities, batch_size, max_batches=None):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    features = []
    class_targets = []
    perclos_targets = []
    for step, batch in enumerate(loader, start=1):
        batch_features, batch_classes, batch_perclos = flatten_baseline_batch(batch, enabled_modalities)
        features.append(batch_features)
        class_targets.append(batch_classes)
        perclos_targets.append(batch_perclos)
        if max_batches is not None and step >= max_batches:
            break
    if not features:
        raise RuntimeError("dataset collection produced no batches")
    return (
        torch.cat(features).numpy(),
        torch.cat(class_targets).numpy(),
        torch.cat(perclos_targets),
    )


def _require_sklearn():
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import Ridge
        from sklearn.linear_model import RidgeClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC
        from sklearn.svm import LinearSVR
    except ImportError as exc:
        raise ImportError(
            "SVM and Random Forest baselines require scikit-learn. "
            "Install it with `conda run -n torch python -m pip install scikit-learn`."
        ) from exc
    return (
        RandomForestClassifier,
        RandomForestRegressor,
        Ridge,
        RidgeClassifier,
        LinearSVC,
        LinearSVR,
        StandardScaler,
        make_pipeline,
    )


def _run_sklearn_baseline(
    model_name,
    train_dataset,
    eval_dataset,
    enabled_modalities,
    batch_size,
    seed,
    max_batches,
    eval_max_batches,
    run_dir,
    random_forest_estimators,
    random_forest_max_depth,
    random_forest_max_features,
    svm_c,
    label_mode,
    num_classes,
    target,
):
    (
        RandomForestClassifier,
        RandomForestRegressor,
        Ridge,
        RidgeClassifier,
        LinearSVC,
        LinearSVR,
        StandardScaler,
        make_pipeline,
    ) = _require_sklearn()
    train_x, train_y, train_perclos = _collect_flat_dataset(
        train_dataset,
        enabled_modalities,
        batch_size=batch_size,
        max_batches=max_batches,
    )
    test_x, test_y, test_perclos = _collect_flat_dataset(
        eval_dataset,
        enabled_modalities,
        batch_size=batch_size,
        max_batches=eval_max_batches,
    )

    if model_name == "svm":
        estimator = (
            LinearSVR(C=svm_c, random_state=seed, max_iter=5000)
            if target == "regression"
            else LinearSVC(C=svm_c, class_weight="balanced", random_state=seed, max_iter=5000)
        )
        model = make_pipeline(StandardScaler(), estimator)
    elif model_name == "random_forest":
        if target == "regression":
            model = RandomForestRegressor(
                n_estimators=random_forest_estimators,
                max_depth=random_forest_max_depth,
                max_features=random_forest_max_features,
                random_state=seed,
                n_jobs=-1,
            )
        else:
            model = RandomForestClassifier(
                n_estimators=random_forest_estimators,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )
    elif model_name == "ridge":
        estimator = Ridge() if target == "regression" else RidgeClassifier(class_weight="balanced")
        model = make_pipeline(StandardScaler(), estimator)
    else:
        raise ValueError(f"unsupported sklearn baseline: {model_name}")

    if target == "regression":
        model.fit(train_x, train_perclos.numpy())
        perclos_predictions = torch.as_tensor(model.predict(test_x), dtype=torch.float32).clamp(0.0, 1.0)
        predictions = perclos_to_class(perclos_predictions, label_mode=label_mode)
    else:
        model.fit(train_x, train_y)
        predictions = torch.as_tensor(model.predict(test_x), dtype=torch.long)
        perclos_predictions = predictions.float() / float(num_classes - 1)
    targets = torch.as_tensor(test_y, dtype=torch.long)
    classification = _classification_metrics(predictions, targets, num_classes=num_classes)
    regression = _regression_metrics(perclos_predictions.float(), test_perclos.float())

    metrics = {
        "test_accuracy": classification["accuracy"],
        "test_macro_f1": classification["macro_f1"],
        "test_balanced_accuracy": classification["balanced_accuracy"],
        "test_cohen_kappa": classification["cohen_kappa"],
        **{
            f"test_{name}": value
            for name, value in classification.items()
            if name.startswith("class_")
        },
        "test_mae": regression["mae"],
        "test_rmse": regression["rmse"],
        "test_pearson": regression["pearson"],
        "test_confusion_matrix": json.dumps(classification["confusion_matrix"]),
        "test_steps": math.ceil(len(test_y) / batch_size),
        "epochs_ran": 1,
        "steps": math.ceil(len(train_y) / batch_size),
        "best_epoch": 1,
        "baseline_model": model_name,
        "baseline_target": target,
        "random_forest_max_depth": random_forest_max_depth if model_name == "random_forest" else "",
        "random_forest_max_features": random_forest_max_features if model_name == "random_forest" else "",
        "modalities": ",".join(enabled_modalities),
        "label_mode": label_mode,
        "num_classes": num_classes,
        "run_dir": str(run_dir),
    }
    _write_metrics(run_dir, metrics)
    return metrics


def run_baseline(
    model_name="mlp",
    data_mode="synthetic",
    data_root=DEFAULT_SEED_VIG_ROOT,
    epochs=1,
    subjects=2,
    windows_per_subject=16,
    sequence_length=8,
    batch_size=16,
    embedding_dim=64,
    learning_rate=1e-3,
    seed=0,
    device="cpu",
    max_batches=None,
    eval_max_batches=None,
    split="train",
    eval_split="test",
    split_strategy="within_experiment_5fold",
    fold=0,
    validation_fold=None,
    enabled_modalities=("eeg", "eog"),
    run_dir=None,
    random_forest_estimators=200,
    random_forest_max_depth=12,
    random_forest_max_features="sqrt",
    svm_c=1.0,
    label_mode="three_class",
    target="classification",
):
    model_name = model_name.lower()
    if model_name not in SUPPORTED_BASELINES:
        raise ValueError(f"model_name must be one of: {SUPPORTED_BASELINES}")
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f"target must be one of: {SUPPORTED_TARGETS}")
    enabled_modalities = parse_modalities(enabled_modalities)
    num_classes = label_mode_num_classes(label_mode)
    device = torch.device(device)
    run_dir = _make_run_dir(run_dir, data_mode, model_name)

    train_dataset = _make_dataset(
        data_mode,
        data_root,
        subjects,
        windows_per_subject,
        sequence_length,
        split,
        split_strategy,
        fold,
        validation_fold,
        seed,
        label_mode,
    )
    if data_mode == "synthetic":
        eval_dataset = train_dataset
    else:
        eval_dataset = _make_dataset(
            data_mode,
            data_root,
            subjects,
            windows_per_subject,
            sequence_length,
            eval_split,
            split_strategy,
            fold,
            validation_fold,
            seed,
            label_mode,
        )

    if model_name in ("mlp", "gru", "delta_tcn"):
        return _run_deep_baseline(
            model_name=model_name,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            enabled_modalities=enabled_modalities,
            epochs=epochs,
            batch_size=batch_size,
            embedding_dim=embedding_dim,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
            max_batches=max_batches,
            eval_max_batches=eval_max_batches,
            run_dir=run_dir,
            label_mode=label_mode,
            num_classes=num_classes,
            target=target,
        )
    return _run_sklearn_baseline(
        model_name=model_name,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        enabled_modalities=enabled_modalities,
        batch_size=batch_size,
        seed=seed,
        max_batches=max_batches,
        eval_max_batches=eval_max_batches,
        run_dir=run_dir,
        random_forest_estimators=random_forest_estimators,
        random_forest_max_depth=random_forest_max_depth,
        random_forest_max_features=random_forest_max_features,
        svm_c=svm_c,
        label_mode=label_mode,
        num_classes=num_classes,
        target=target,
    )


def main():
    parser = argparse.ArgumentParser(description="Run simple SEED-VIG baseline models.")
    parser.add_argument("--model", choices=SUPPORTED_BASELINES, default="mlp")
    parser.add_argument("--data-mode", choices=("synthetic", "seed_vig"), default="synthetic")
    parser.add_argument("--data-root", default=str(DEFAULT_SEED_VIG_ROOT))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--subjects", type=int, default=2)
    parser.add_argument("--windows-per-subject", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--eval-max-batches", type=int, default=None)
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="train")
    parser.add_argument("--eval-split", choices=("all", "train", "val", "test"), default="test")
    parser.add_argument(
        "--split-strategy",
        choices=("within_experiment_5fold", "group_subject"),
        default="within_experiment_5fold",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--validation-fold", type=int, default=None)
    parser.add_argument("--modalities", default="eeg,eog")
    parser.add_argument("--label-mode", choices=LABEL_MODE_CHOICES, default="three_class")
    parser.add_argument("--target", choices=SUPPORTED_TARGETS, default="classification")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--random-forest-estimators", type=int, default=200)
    parser.add_argument("--random-forest-max-depth", type=int, default=12)
    parser.add_argument("--random-forest-max-features", default="sqrt")
    parser.add_argument("--svm-c", type=float, default=1.0)
    args = parser.parse_args()

    metrics = run_baseline(
        model_name=args.model,
        data_mode=args.data_mode,
        data_root=args.data_root,
        epochs=args.epochs,
        subjects=args.subjects,
        windows_per_subject=args.windows_per_subject,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        max_batches=args.max_batches,
        eval_max_batches=args.eval_max_batches,
        split=args.split,
        eval_split=args.eval_split,
        split_strategy=args.split_strategy,
        fold=args.fold,
        validation_fold=args.validation_fold,
        enabled_modalities=parse_modalities(args.modalities),
        run_dir=args.run_dir,
        random_forest_estimators=args.random_forest_estimators,
        random_forest_max_depth=args.random_forest_max_depth,
        random_forest_max_features=args.random_forest_max_features,
        svm_c=args.svm_c,
        label_mode=args.label_mode,
        target=args.target,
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
