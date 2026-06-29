from torch.utils.data import Dataset
import torch
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from collections import Counter


DEFAULT_SEED_VIG_ROOT = Path(__file__).resolve().parents[2] / "data" / "SEED-VIG"
SEED_VIG_WINDOWS_PER_EXPERIMENT = 885
SEED_VIG_SESSION_LENGTH = 177
LABEL_MODE_CHOICES = ("three_class", "binary")


def perclos_to_vigilance_class(perclos):
    """Map continuous PERCLOS to Awake/Tired/Drowsy labels."""
    values = torch.as_tensor(perclos, dtype=torch.float32)
    labels = torch.zeros_like(values, dtype=torch.long)
    labels = torch.where(values > 0.35, torch.ones_like(labels), labels)
    labels = torch.where(values > 0.70, torch.full_like(labels, 2), labels)
    return labels


def perclos_to_binary_vigilance_class(perclos):
    """Map continuous PERCLOS to Awake/Fatigue labels for HMS-TENet-style binary comparison."""
    values = torch.as_tensor(perclos, dtype=torch.float32)
    return (values > 0.35).long()


def label_mode_num_classes(label_mode):
    if label_mode == "three_class":
        return 3
    if label_mode == "binary":
        return 2
    raise ValueError(f"label_mode must be one of: {LABEL_MODE_CHOICES}")


def perclos_to_class(perclos, label_mode="three_class"):
    if label_mode == "three_class":
        return perclos_to_vigilance_class(perclos)
    if label_mode == "binary":
        return perclos_to_binary_vigilance_class(perclos)
    raise ValueError(f"label_mode must be one of: {LABEL_MODE_CHOICES}")


def perclos_to_ordinal_targets(class_labels, num_classes=3):
    """Encode class labels as cumulative ordinal targets."""
    labels = torch.as_tensor(class_labels, dtype=torch.long)
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    return torch.stack([(labels > threshold).float() for threshold in range(num_classes - 1)], dim=-1)


@dataclass(frozen=True)
class SeedVIGFilePair:
    experiment_id: str
    subject_id: int
    eeg_path: Path
    forehead_eeg_path: Path
    eog_path: Path
    label_path: Path


@dataclass(frozen=True)
class SeedVIGSequenceIndex:
    experiment_index: int
    start: int
    session_fold: int


def _loadmat(path):
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise ImportError(
            "scipy is required to read SEED-VIG .mat files. "
            "Install it in the active environment, e.g. `python -m pip install scipy`."
        ) from exc
    return loadmat(path)


def _subject_id_from_stem(stem):
    return int(stem.split("_", 1)[0])


def discover_seed_vig_files(root_path=DEFAULT_SEED_VIG_ROOT):
    root = Path(root_path)
    if not root.exists():
        raise FileNotFoundError(f"SEED-VIG root not found: {root}")

    eeg_dir = root / "EEG_Feature_2Hz"
    forehead_dir = root / "Forehead_EEG" / "EEG_Feature_2Hz"
    eog_dir = root / "EOG_Feature"
    label_dir = root / "perclos_labels"
    for directory in (eeg_dir, forehead_dir, eog_dir, label_dir):
        if not directory.exists():
            raise FileNotFoundError(f"Required SEED-VIG directory not found: {directory}")

    pairs = []
    for eeg_path in sorted(eeg_dir.glob("*.mat"), key=lambda item: item.name):
        forehead_path = forehead_dir / eeg_path.name
        eog_path = eog_dir / eeg_path.name
        label_path = label_dir / eeg_path.name
        missing = [
            str(path)
            for path in (forehead_path, eog_path, label_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing paired SEED-VIG files for {eeg_path.name}: {missing}"
            )
        pairs.append(
            SeedVIGFilePair(
                experiment_id=eeg_path.stem,
                subject_id=_subject_id_from_stem(eeg_path.stem),
                eeg_path=eeg_path,
                forehead_eeg_path=forehead_path,
                eog_path=eog_path,
                label_path=label_path,
            )
        )
    return pairs


def _read_feature_array(path, key, expected_dims):
    mat = _loadmat(path)
    if key not in mat:
        available = [name for name in mat if not name.startswith("__")]
        raise KeyError(f"{path} does not contain key `{key}`. Available: {available}")
    value = np.asarray(mat[key], dtype=np.float32)
    if value.ndim != expected_dims:
        raise ValueError(f"{path}:{key} expected {expected_dims} dims, got {value.shape}")
    return value


def load_seed_vig_experiment(pair, eeg_feature="de_LDS", eog_method="features_table_ica"):
    eeg = _read_feature_array(pair.eeg_path, eeg_feature, expected_dims=3)
    forehead = _read_feature_array(pair.forehead_eeg_path, eeg_feature, expected_dims=3)
    eog = _read_feature_array(pair.eog_path, eog_method, expected_dims=2)
    perclos = _read_feature_array(pair.label_path, "perclos", expected_dims=2).reshape(-1)

    eeg = np.concatenate([eeg, forehead], axis=0).transpose(1, 0, 2)
    if eeg.shape != (SEED_VIG_WINDOWS_PER_EXPERIMENT, 21, 25):
        raise ValueError(f"{pair.experiment_id} EEG shape mismatch: {eeg.shape}")
    if eog.shape != (SEED_VIG_WINDOWS_PER_EXPERIMENT, 36):
        raise ValueError(f"{pair.experiment_id} EOG shape mismatch: {eog.shape}")
    if perclos.shape != (SEED_VIG_WINDOWS_PER_EXPERIMENT,):
        raise ValueError(f"{pair.experiment_id} PERCLOS shape mismatch: {perclos.shape}")

    return {
        "eeg": torch.from_numpy(eeg),
        "eog": torch.from_numpy(eog.astype(np.float32)),
        "perclos": torch.from_numpy(np.clip(perclos.astype(np.float32), 0.0, 1.0)),
    }


def _resolve_validation_fold(fold, validation_fold):
    if validation_fold is None:
        validation_fold = (fold + 1) % 5
    validation_fold = int(validation_fold)
    if validation_fold < 0 or validation_fold > 4:
        raise ValueError("validation_fold must be in [0, 4]")
    if validation_fold == fold:
        raise ValueError("validation_fold must be different from test fold")
    return validation_fold


def _sequence_allowed_by_split(
    subject_id,
    session_fold,
    split,
    split_strategy,
    fold,
    all_subjects,
    validation_fold=None,
):
    if split == "all":
        return True

    validation_fold = _resolve_validation_fold(fold, validation_fold)
    if split_strategy == "within_experiment_5fold":
        is_test = session_fold == fold
        is_val = session_fold == validation_fold
    elif split_strategy == "group_subject":
        test_subjects = set(all_subjects[fold::5])
        val_subjects = set(all_subjects[validation_fold::5])
        is_test = subject_id in test_subjects
        is_val = subject_id in val_subjects
    else:
        raise ValueError(f"Unsupported split_strategy: {split_strategy}")

    if split == "test":
        return is_test
    if split == "val":
        return is_val
    if split == "train":
        return not is_test and not is_val
    raise ValueError("split must be one of: all, train, val, test")


class SeedVIGFeatureSequenceDataset(Dataset):
    """Real SEED-VIG feature dataset returning EEG/EOG temporal sequences."""

    def __init__(
        self,
        root_path=DEFAULT_SEED_VIG_ROOT,
        sequence_length=8,
        eeg_feature="de_LDS",
        eog_method="features_table_ica",
        split="all",
        split_strategy="within_experiment_5fold",
        fold=0,
        validation_fold=None,
        label_mode="three_class",
    ):
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        if fold < 0 or fold > 4:
            raise ValueError("fold must be in [0, 4]")

        self.root_path = Path(root_path)
        self.sequence_length = int(sequence_length)
        self.eeg_feature = eeg_feature
        self.eog_method = eog_method
        self.split = split
        self.split_strategy = split_strategy
        self.fold = int(fold)
        self.validation_fold = _resolve_validation_fold(self.fold, validation_fold)
        self.label_mode = label_mode
        self.num_classes = label_mode_num_classes(label_mode)
        self.file_pairs = discover_seed_vig_files(self.root_path)
        self.all_subjects = sorted({pair.subject_id for pair in self.file_pairs})
        self.experiments = [
            load_seed_vig_experiment(pair, eeg_feature=eeg_feature, eog_method=eog_method)
            for pair in self.file_pairs
        ]
        self.sequence_index = self._build_sequence_index()

    def _build_sequence_index(self):
        sequence_index = []
        for experiment_index, pair in enumerate(self.file_pairs):
            for session_fold in range(5):
                session_start = session_fold * SEED_VIG_SESSION_LENGTH
                session_stop = session_start + SEED_VIG_SESSION_LENGTH
                last_start = session_stop - self.sequence_length
                if last_start < session_start:
                    continue
                if not _sequence_allowed_by_split(
                    pair.subject_id,
                    session_fold,
                    self.split,
                    self.split_strategy,
                    self.fold,
                    self.all_subjects,
                    validation_fold=self.validation_fold,
                ):
                    continue
                for start in range(session_start, last_start + 1):
                    sequence_index.append(
                        SeedVIGSequenceIndex(
                            experiment_index=experiment_index,
                            start=start,
                            session_fold=session_fold,
                        )
                    )
        return sequence_index

    def __len__(self):
        return len(self.sequence_index)

    def __getitem__(self, index):
        item = self.sequence_index[index]
        pair = self.file_pairs[item.experiment_index]
        experiment = self.experiments[item.experiment_index]
        start = item.start
        stop = start + self.sequence_length
        perclos_seq = experiment["perclos"][start:stop].float()
        class_label = perclos_to_class(perclos_seq[-1], label_mode=self.label_mode)

        return {
            "subject_id": torch.tensor(pair.subject_id, dtype=torch.long),
            "session_id": torch.tensor(item.session_fold, dtype=torch.long),
            "experiment_id": pair.experiment_id,
            "window_index": torch.tensor(start, dtype=torch.long),
            "session_fold": torch.tensor(item.session_fold, dtype=torch.long),
            "window_start_time": torch.tensor(float(start * 8), dtype=torch.float32),
            "window_end_time": torch.tensor(float(stop * 8), dtype=torch.float32),
            "modalities": {
                "eeg": experiment["eeg"][start:stop].float(),
                "eog": experiment["eog"][start:stop].float(),
            },
            "modality_mask": {
                "eeg": torch.tensor(1.0, dtype=torch.float32),
                "eog": torch.tensor(1.0, dtype=torch.float32),
                "ecg": torch.tensor(0.0, dtype=torch.float32),
                "resp": torch.tensor(0.0, dtype=torch.float32),
            },
            "targets": {
                "perclos": perclos_seq,
                "class": class_label,
                "ordinal": perclos_to_ordinal_targets(class_label, num_classes=self.num_classes).float(),
            },
        }


def summarize_seed_vig_dataset(root_path=DEFAULT_SEED_VIG_ROOT, eeg_feature="de_LDS", eog_method="features_table_ica"):
    pairs = discover_seed_vig_files(root_path)
    class_counts = Counter()
    samples_per_file = []
    for pair in pairs:
        experiment = load_seed_vig_experiment(pair, eeg_feature=eeg_feature, eog_method=eog_method)
        labels = perclos_to_vigilance_class(experiment["perclos"])
        class_counts.update(labels.tolist())
        samples_per_file.append(int(experiment["perclos"].numel()))
    sample_counts = sorted(set(samples_per_file))
    return {
        "experiments": len(pairs),
        "samples_per_experiment": sample_counts[0] if len(sample_counts) == 1 else sample_counts,
        "class_counts": dict(sorted(class_counts.items())),
        "experiment_ids": [pair.experiment_id for pair in pairs],
    }


class SyntheticSeedVIGSequenceDataset(Dataset):
    """Synthetic SEED-VIG-shaped data for wiring tests before real data exists."""

    def __init__(
        self,
        subjects=2,
        windows_per_subject=16,
        sequence_length=8,
        eeg_channels=21,
        eeg_freq_bins=25,
        eog_features=36,
        seed=0,
        label_mode="three_class",
    ):
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        if windows_per_subject < sequence_length:
            raise ValueError("windows_per_subject must be >= sequence_length")

        self.subjects = int(subjects)
        self.windows_per_subject = int(windows_per_subject)
        self.sequence_length = int(sequence_length)
        self.eeg_channels = int(eeg_channels)
        self.eeg_freq_bins = int(eeg_freq_bins)
        self.eog_features = int(eog_features)
        self.label_mode = label_mode
        self.num_classes = label_mode_num_classes(label_mode)

        generator = torch.Generator().manual_seed(seed)
        self.eeg = torch.randn(
            self.subjects,
            self.windows_per_subject,
            self.eeg_channels,
            self.eeg_freq_bins,
            generator=generator,
        )
        self.eog = torch.randn(
            self.subjects,
            self.windows_per_subject,
            self.eog_features,
            generator=generator,
        )

        base = torch.linspace(0.05, 0.95, self.windows_per_subject)
        noise = 0.03 * torch.randn(self.subjects, self.windows_per_subject, generator=generator)
        self.perclos = torch.clamp(base.unsqueeze(0) + noise, min=0.0, max=1.0)

        self.index = []
        max_start = self.windows_per_subject - self.sequence_length
        for subject_id in range(self.subjects):
            for start in range(max_start + 1):
                self.index.append((subject_id, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        subject_id, start = self.index[index]
        stop = start + self.sequence_length
        perclos_seq = self.perclos[subject_id, start:stop].float()
        class_label = perclos_to_class(perclos_seq[-1], label_mode=self.label_mode)
        ordinal_label = perclos_to_ordinal_targets(class_label, num_classes=self.num_classes)

        return {
            "subject_id": torch.tensor(subject_id, dtype=torch.long),
            "session_id": torch.tensor(0, dtype=torch.long),
            "window_start_time": torch.tensor(float(start * 8), dtype=torch.float32),
            "window_end_time": torch.tensor(float(stop * 8), dtype=torch.float32),
            "modalities": {
                "eeg": self.eeg[subject_id, start:stop].float(),
                "eog": self.eog[subject_id, start:stop].float(),
            },
            "modality_mask": {
                "eeg": torch.tensor(1.0, dtype=torch.float32),
                "eog": torch.tensor(1.0, dtype=torch.float32),
                "ecg": torch.tensor(0.0, dtype=torch.float32),
                "resp": torch.tensor(0.0, dtype=torch.float32),
            },
            "targets": {
                "perclos": perclos_seq,
                "class": class_label,
                "ordinal": ordinal_label.float(),
            },
        }


class CurrentDataSet(Dataset):
    def __init__(self,data_path):
        self.EEG_DATA=np.load(data_path+'EEG_DATA.npy')
        self.EOG_DATA = np.load(data_path + 'EOG_DATA.npy')
        self.LABEL_DATA=np.load(data_path+'LABEL_DATA.npy')
    def __len__(self):
        return len(self.LABEL_DATA)
    def getClassWeight(self):
        pass
    def __getitem__(self, index):
        EEG=self.EEG_DATA[index]
        EOG=self.EOG_DATA[index]
        LABEL=self.LABEL_DATA[index]
        EEG=torch.tensor(EEG, dtype=torch.float32)
        EOG=torch.tensor(EOG, dtype=torch.float32)
        LABEL=torch.tensor(LABEL, dtype=torch.float32)
        return EEG,EOG,LABEL
