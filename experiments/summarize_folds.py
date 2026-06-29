import argparse
import csv
import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_METRICS = (
    "test_accuracy",
    "test_macro_f1",
    "test_balanced_accuracy",
    "test_cohen_kappa",
    "test_class_0_precision",
    "test_class_0_recall",
    "test_class_0_f1",
    "test_class_1_precision",
    "test_class_1_recall",
    "test_class_1_f1",
    "test_class_2_precision",
    "test_class_2_recall",
    "test_class_2_f1",
    "test_mae",
    "test_rmse",
    "test_pearson",
    "test_loss",
    "best_epoch",
    "epochs_ran",
)


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _parse_confusion_matrix(value):
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list) or not value:
        return None
    try:
        matrix = [[int(item) for item in row] for row in value]
    except (TypeError, ValueError):
        return None
    if any(len(row) != len(matrix) for row in matrix):
        return None
    return matrix


def _classification_metrics_from_confusion(confusion):
    num_classes = len(confusion)
    total = sum(sum(row) for row in confusion)
    correct = sum(confusion[index][index] for index in range(num_classes))
    accuracy = _safe_divide(correct, total)

    row_totals = [sum(row) for row in confusion]
    column_totals = [sum(confusion[row][column] for row in range(num_classes)) for column in range(num_classes)]
    expected_accuracy = _safe_divide(
        sum(row_totals[index] * column_totals[index] for index in range(num_classes)),
        total * total,
    )
    if expected_accuracy == 1.0:
        cohen_kappa = 0.0
    else:
        cohen_kappa = _safe_divide(accuracy - expected_accuracy, 1.0 - expected_accuracy)

    precisions = []
    recalls = []
    f1_scores = []
    for class_index in range(num_classes):
        true_positive = confusion[class_index][class_index]
        false_positive = column_totals[class_index] - true_positive
        false_negative = row_totals[class_index] - true_positive
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2.0 * precision * recall, precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    metrics = {
        "test_accuracy": accuracy,
        "test_macro_f1": sum(f1_scores) / num_classes,
        "test_balanced_accuracy": sum(recalls) / num_classes,
        "test_cohen_kappa": cohen_kappa,
    }
    for class_index in range(num_classes):
        metrics[f"test_class_{class_index}_precision"] = precisions[class_index]
        metrics[f"test_class_{class_index}_recall"] = recalls[class_index]
        metrics[f"test_class_{class_index}_f1"] = f1_scores[class_index]
    return metrics


def augment_classification_metrics(row):
    row = dict(row)
    confusion = _parse_confusion_matrix(row.get("test_confusion_matrix"))
    if confusion is None:
        return row
    derived = _classification_metrics_from_confusion(confusion)
    for name, value in derived.items():
        row.setdefault(name, value)
    return row


def load_latest_metrics(run_dir):
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "best_model.pt"
    final_metrics_path = run_dir / "final_metrics.json"
    jsonl_path = run_dir / "metrics.jsonl"
    csv_path = run_dir / "metrics.csv"

    if final_metrics_path.exists():
        return augment_classification_metrics(json.loads(final_metrics_path.read_text(encoding="utf-8")))

    if jsonl_path.exists():
        lines = [line.strip() for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
        rows = [json.loads(line) for line in lines if line]
        if not rows:
            raise ValueError(f"empty metrics.jsonl: {jsonl_path}")
        for row in reversed(rows):
            if any(name.startswith("test_") for name in row):
                return augment_classification_metrics(row)

    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            for row in reversed(rows):
                if any(name.startswith("test_") and row.get(name) not in (None, "") for name in row):
                    return augment_classification_metrics(row)

    if checkpoint_path.exists():
        try:
            import torch

            try:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            except TypeError:
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
            metrics = checkpoint.get("metrics")
            if isinstance(metrics, dict):
                metrics = dict(metrics)
                metrics.setdefault("best_epoch", checkpoint.get("epoch"))
                metrics.setdefault("best_model_path", str(checkpoint_path))
                return augment_classification_metrics(metrics)
        except Exception:
            pass

    if jsonl_path.exists():
        if rows:
            return augment_classification_metrics(rows[-1])

    if csv_path.exists():
        if not rows:
            raise ValueError(f"empty metrics.csv: {csv_path}")
        return augment_classification_metrics(rows[-1])

    raise FileNotFoundError(f"missing metrics.jsonl or metrics.csv in {run_dir}")


def discover_fold_run_dirs(run_root="runs", prefix="seed_vig_baseline_best_f", folds=(0, 1, 2, 3, 4)):
    run_root = Path(run_root)
    return [run_root / f"{prefix}{fold}" for fold in folds]


def summarize_fold_runs(run_dirs, metrics=DEFAULT_METRICS):
    found_runs = []
    missing_runs = []
    rows = []

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        try:
            row = load_latest_metrics(run_dir)
        except FileNotFoundError:
            missing_runs.append(str(run_dir))
            continue
        found_runs.append(str(run_dir))
        rows.append(row)

    metric_summary = {}
    for metric in metrics:
        values = []
        for row in rows:
            value = _as_float(row.get(metric))
            if value is not None:
                values.append(value)
        if not values:
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        metric_summary[metric] = {
            "mean": mean,
            "std": math.sqrt(variance),
            "count": len(values),
            "values": values,
        }

    return {
        "fold_count": len(found_runs),
        "found_runs": found_runs,
        "missing_runs": missing_runs,
        "metrics": metric_summary,
    }


def format_summary(summary):
    lines = []
    lines.append(f"Found folds: {summary['fold_count']}")

    if summary["missing_runs"]:
        lines.append("Missing runs:")
        for run_dir in summary["missing_runs"]:
            lines.append(f"  {run_dir}")

    if not summary["metrics"]:
        lines.append("No numeric metrics found.")
        return "\n".join(lines)

    lines.append("")
    lines.append(f"{'metric':<24} {'mean':>12} {'std':>12} {'n':>4}  values")
    lines.append("-" * 80)
    for metric, item in summary["metrics"].items():
        values = ", ".join(f"{value:.6f}" for value in item["values"])
        lines.append(
            f"{metric:<24} {item['mean']:>12.6f} {item['std']:>12.6f} {item['count']:>4}  {values}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Summarize SEED-VIG fold runs as mean +/- std.")
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--prefix", default="seed_vig_baseline_best_f")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--run-dirs", nargs="+", default=None)
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    if args.run_dirs is not None:
        run_dirs = [Path(path) for path in args.run_dirs]
    else:
        run_dirs = discover_fold_run_dirs(
            run_root=args.run_root,
            prefix=args.prefix,
            folds=args.folds,
        )

    summary = summarize_fold_runs(run_dirs, metrics=tuple(args.metrics))
    print(format_summary(summary))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
