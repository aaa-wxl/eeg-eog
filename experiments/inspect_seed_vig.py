import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.data_processing import DEFAULT_SEED_VIG_ROOT, discover_seed_vig_files, summarize_seed_vig_dataset


def main():
    parser = argparse.ArgumentParser(description="Inspect local SEED-VIG feature files.")
    parser.add_argument("--data-root", default=str(DEFAULT_SEED_VIG_ROOT))
    parser.add_argument("--eeg-feature", default="de_LDS")
    parser.add_argument("--eog-method", default="features_table_ica")
    args = parser.parse_args()

    pairs = discover_seed_vig_files(args.data_root)
    summary = summarize_seed_vig_dataset(
        args.data_root,
        eeg_feature=args.eeg_feature,
        eog_method=args.eog_method,
    )
    print(f"data_root: {args.data_root}")
    print(f"experiments: {summary['experiments']}")
    print(f"samples_per_experiment: {summary['samples_per_experiment']}")
    print(f"class_counts: {summary['class_counts']}")
    print("paired_files:")
    for pair in pairs:
        print(f"- {pair.experiment_id}: subject={pair.subject_id}")


if __name__ == "__main__":
    main()
