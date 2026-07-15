import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
REPAIRED_ROOT = REPO_ROOT / "HMS-TENet-repro-original"


def make_ablation_specs():
    return {
        "full_model": {
            "runner": "ours",
            "prefix": "paper_full_model",
            "args": {},
        },
        "no_temporal_transformer": {
            "runner": "ours",
            "prefix": "paper_no_temporal_transformer",
            "args": {"temporal_layers": 0},
        },
        "delta_gate": {
            "runner": "ours",
            "prefix": "paper_delta_gate",
            "args": {"temporal_model": "delta_gate"},
        },
        "eeg_only": {
            "runner": "ours",
            "prefix": "paper_eeg_only",
            "args": {"modalities": "eeg"},
        },
        "eog_only": {
            "runner": "ours",
            "prefix": "paper_eog_only",
            "args": {"modalities": "eog"},
        },
        "no_modality_dropout": {
            "runner": "ours",
            "prefix": "paper_no_modality_dropout",
            "args": {"eog_dropout": 0.0},
        },
        "concat_fusion": {
            "runner": "ours",
            "prefix": "paper_concat_fusion",
            "args": {"fusion_mode": "concat"},
        },
        "concat_regression": {
            "runner": "ours",
            "prefix": "paper_concat_regression",
            "args": {"fusion_mode": "concat", "loss_mode": "regression"},
        },
        "no_ordinal_head": {
            "runner": "ours",
            "prefix": "paper_no_ordinal_head",
            "args": {"loss_mode": "classification_regression"},
        },
        "no_classification_head": {
            "runner": "ours",
            "prefix": "paper_no_classification_head",
            "args": {"loss_mode": "ordinal_regression"},
        },
        "random_forest": {
            "runner": "baseline",
            "prefix": "paper_random_forest",
            "args": {"model": "random_forest"},
        },
        "delta_tcn": {
            "runner": "baseline",
            "prefix": "paper_delta_tcn",
            "args": {"model": "delta_tcn"},
        },
        "repaired_hmstenet": {
            "runner": "repaired",
            "prefix": "paper_repaired_hmstenet",
            "args": {},
        },
    }


def _add_flag(command, name, value):
    if value is None:
        return
    flag = "--" + name.replace("_", "-")
    if isinstance(value, bool):
        if value:
            command.append(flag)
        return
    command.extend([flag, str(value)])


def _add_flags(command, values):
    for name, value in values.items():
        _add_flag(command, name, value)


def _run_dir(args, spec, fold):
    run_root = Path(args.repaired_run_root) if spec["runner"] == "repaired" else Path(args.run_root)
    prefix = spec["prefix"]
    if args.split_strategy != "within_experiment_5fold":
        prefix = f"{prefix}_{args.split_strategy}"
    return run_root / f"{prefix}_f{fold}"


def build_command(spec, args, fold):
    if spec["runner"] == "ours":
        command = [sys.executable, str(PROJECT_ROOT / "experiments" / "train_placeholder.py")]
        values = {
            "data_mode": "seed_vig",
            "data_root": args.data_root,
            "epochs": args.epochs,
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "embedding_dim": args.embedding_dim,
            "attention_heads": args.attention_heads,
            "temporal_layers": 1,
            "temporal_model": "transformer",
            "fusion_mode": args.fusion_mode,
            "eog_dropout": args.eog_dropout,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "max_batches": args.max_batches,
            "eval_max_batches": args.eval_max_batches,
            "split": "train",
            "validation_split": "val",
            "eval_split": "test",
            "split_strategy": args.split_strategy,
            "fold": fold,
            "validation_fold": args.validation_fold,
            "modalities": "eeg,eog",
            "loss_mode": "full",
            "pearson_loss_weight": args.pearson_loss_weight,
            "label_mode": args.label_mode,
            "run_dir": _run_dir(args, spec, fold),
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_min_delta": args.early_stopping_min_delta,
            "device": args.device,
            "tensorboard": args.tensorboard,
        }
    elif spec["runner"] == "baseline":
        command = [sys.executable, str(PROJECT_ROOT / "experiments" / "train_baselines.py")]
        values = {
            "model": spec["args"]["model"],
            "data_mode": "seed_vig",
            "data_root": args.data_root,
            "epochs": args.epochs,
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "embedding_dim": args.embedding_dim,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "max_batches": args.max_batches,
            "eval_max_batches": args.eval_max_batches,
            "split": "train",
            "eval_split": "test",
            "split_strategy": args.split_strategy,
            "fold": fold,
            "validation_fold": args.validation_fold,
            "modalities": "eeg,eog",
            "label_mode": args.label_mode,
            "run_dir": _run_dir(args, spec, fold),
            "device": args.device,
            "random_forest_estimators": args.random_forest_estimators,
        }
    elif spec["runner"] == "repaired":
        command = [sys.executable, str(REPAIRED_ROOT / "experiments" / "train_original_hmstenet.py")]
        values = {
            "data_root": args.data_root,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "max_batches": args.max_batches,
            "eval_max_batches": args.eval_max_batches,
            "split": "train",
            "validation_split": "val",
            "eval_split": "test",
            "split_strategy": args.split_strategy,
            "fold": fold,
            "validation_fold": args.validation_fold,
            "sequence_length": args.sequence_length,
            "label_mode": args.label_mode,
            "run_dir": _run_dir(args, spec, fold),
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_min_delta": args.early_stopping_min_delta,
            "device": args.device,
            "tensorboard": args.tensorboard,
        }
    else:
        raise ValueError(f"unknown runner: {spec['runner']}")

    values.update(spec["args"])
    _add_flags(command, values)
    return command


def main():
    parser = argparse.ArgumentParser(description="Run paper ablation variants under one protocol.")
    parser.add_argument("--data-root", default=str(REPO_ROOT / "data" / "SEED-VIG"))
    parser.add_argument("--run-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--repaired-run-root", default=str(REPAIRED_ROOT / "runs"))
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--fusion-mode", choices=("weighted_sum", "concat"), default="weighted_sum")
    parser.add_argument("--eog-dropout", type=float, default=0.2)
    parser.add_argument("--pearson-loss-weight", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--eval-max-batches", type=int, default=None)
    parser.add_argument("--split-strategy", choices=("within_experiment_5fold", "group_subject"), default="within_experiment_5fold")
    parser.add_argument("--validation-fold", type=int, default=None)
    parser.add_argument("--label-mode", choices=("three_class", "binary"), default="three_class")
    parser.add_argument("--random-forest-estimators", type=int, default=200)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    specs = make_ablation_specs()
    if args.list:
        for name in specs:
            print(name)
        return

    variant_names = args.variants or list(specs)
    missing = [name for name in variant_names if name not in specs]
    if missing:
        raise SystemExit(f"unknown variants: {', '.join(missing)}")

    for name in variant_names:
        spec = specs[name]
        for fold in args.folds:
            command = build_command(spec, args, fold)
            print(" ".join(f'"{part}"' if " " in str(part) else str(part) for part in command))
            if not args.dry_run:
                subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)


if __name__ == "__main__":
    main()
