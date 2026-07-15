import argparse
import json
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from experiments.train_placeholder import _evaluate, parse_modalities  # noqa: E402
from model.data_processing import DEFAULT_SEED_VIG_ROOT, SeedVIGFeatureSequenceDataset  # noqa: E402
from model.flexible_network import ExtensibleHMSTENet  # noqa: E402


def _infer_fold_from_run_dir(run_dir):
    match = re.search(r"_f(\d+)$", str(run_dir))
    if match:
        return int(match.group(1))
    raise ValueError("fold was not provided and could not be inferred from run_dir suffix")


def _count_temporal_layers(state_dict, checkpoint_metrics):
    if "temporal_layers" in checkpoint_metrics:
        return int(checkpoint_metrics["temporal_layers"])
    block_ids = set()
    for name in state_dict:
        match = re.match(r"temporal_encoder\.blocks\.(\d+)\.", name)
        if match:
            block_ids.add(int(match.group(1)))
    if block_ids:
        return len(block_ids)
    layer_ids = set()
    for name in state_dict:
        match = re.match(r"temporal_encoder\.layers\.(\d+)\.", name)
        if match:
            layer_ids.add(int(match.group(1)))
    return len(layer_ids)


def _infer_temporal_model(state_dict, checkpoint_metrics):
    if "temporal_model" in checkpoint_metrics:
        return str(checkpoint_metrics["temporal_model"])
    if any(name.startswith("temporal_encoder.blocks.") for name in state_dict):
        return "delta_gate"
    return "transformer"


def _infer_fusion_mode(state_dict, checkpoint_metrics):
    if "fusion_mode" in checkpoint_metrics:
        return str(checkpoint_metrics["fusion_mode"])
    if any(name.startswith("concat_fusion.") for name in state_dict):
        return "concat"
    return "weighted_sum"


def evaluate_checkpoint(
    run_dir,
    data_root=DEFAULT_SEED_VIG_ROOT,
    batch_size=16,
    fold=None,
    validation_fold=None,
    split_strategy="within_experiment_5fold",
    eeg_feature="de_LDS",
    eog_method="features_table_ica",
    attention_heads=4,
    eval_max_batches=None,
    device="cpu",
):
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"missing best checkpoint: {checkpoint_path}")

    if fold is None:
        fold = _infer_fold_from_run_dir(run_dir)

    device = torch.device(device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = checkpoint["model_state_dict"]
    checkpoint_metrics = dict(checkpoint.get("metrics") or {})
    position_embedding = state_dict["position_embedding"]
    sequence_length = int(position_embedding.shape[1])
    embedding_dim = int(position_embedding.shape[2])
    num_classes = int(state_dict["classifier.weight"].shape[0])
    label_mode = str(checkpoint_metrics.get("label_mode", "three_class" if num_classes == 3 else "binary"))
    enabled_modalities = parse_modalities(checkpoint_metrics.get("modalities", "eeg,eog"))
    temporal_layers = _count_temporal_layers(state_dict, checkpoint_metrics)
    temporal_model = _infer_temporal_model(state_dict, checkpoint_metrics)
    fusion_mode = _infer_fusion_mode(state_dict, checkpoint_metrics)
    eeg_encoder = str(checkpoint_metrics.get("eeg_encoder", "mlp"))
    loss_mode = str(checkpoint_metrics.get("loss_mode", "full"))
    pearson_weight = float(checkpoint_metrics.get("pearson_loss_weight", 0.0))

    model = ExtensibleHMSTENet(
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        temporal_layers=temporal_layers,
        attention_heads=attention_heads,
        eeg_encoder=eeg_encoder,
        temporal_model=temporal_model,
        fusion_mode=fusion_mode,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(state_dict)

    validation_dataset = SeedVIGFeatureSequenceDataset(
        root_path=data_root,
        sequence_length=sequence_length,
        eeg_feature=eeg_feature,
        eog_method=eog_method,
        split="val",
        split_strategy=split_strategy,
        fold=fold,
        validation_fold=validation_fold,
        label_mode=label_mode,
    )
    test_dataset = SeedVIGFeatureSequenceDataset(
        root_path=data_root,
        sequence_length=sequence_length,
        eeg_feature=eeg_feature,
        eog_method=eog_method,
        split="test",
        split_strategy=split_strategy,
        fold=fold,
        validation_fold=validation_fold,
        label_mode=label_mode,
    )
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    metrics = dict(checkpoint_metrics)
    metrics.update(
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
    metrics.update(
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
    metrics.update(
        {
            "best_epoch": int(checkpoint.get("epoch", metrics.get("best_epoch", 0))),
            "best_model_path": str(checkpoint_path),
            "run_dir": str(run_dir),
            "selection_metric": str(checkpoint.get("selection_metric", metrics.get("selection_metric", "val_loss"))),
            "label_mode": label_mode,
            "num_classes": num_classes,
            "temporal_model": temporal_model,
            "fusion_mode": fusion_mode,
            "pearson_loss_weight": pearson_weight,
            "fold": fold,
            "validation_fold": validation_dataset.validation_fold,
            "split_strategy": split_strategy,
        }
    )

    output_path = run_dir / "final_metrics.json"
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved fair-eval checkpoint on val and test splits.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root", default=str(DEFAULT_SEED_VIG_ROOT))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--validation-fold", type=int, default=None)
    parser.add_argument("--split-strategy", choices=("within_experiment_5fold", "group_subject"), default="within_experiment_5fold")
    parser.add_argument("--eeg-feature", default="de_LDS")
    parser.add_argument("--eog-method", default="features_table_ica")
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--eval-max-batches", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    metrics = evaluate_checkpoint(
        run_dir=args.run_dir,
        data_root=args.data_root,
        batch_size=args.batch_size,
        fold=args.fold,
        validation_fold=args.validation_fold,
        split_strategy=args.split_strategy,
        eeg_feature=args.eeg_feature,
        eog_method=args.eog_method,
        attention_heads=args.attention_heads,
        eval_max_batches=args.eval_max_batches,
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
