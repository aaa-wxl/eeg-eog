import subprocess
import sys
import tempfile
import unittest
import json
from argparse import Namespace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model.data_processing import (
    SeedVIGFeatureSequenceDataset,
    SyntheticSeedVIGSequenceDataset,
    discover_seed_vig_files,
    perclos_to_binary_vigilance_class,
    perclos_to_ordinal_targets,
    perclos_to_vigilance_class,
    summarize_seed_vig_dataset,
)
from model.flexible_network import (
    ChannelFrequencyEEGEncoder,
    ConvolutionalEEGEncoder,
    ExtensibleHMSTENet,
    FUSION_MODE_CHOICES,
    GraphEEGEncoder,
    TemporalDeltaGateEncoder,
)
from model.training_utils import apply_auxiliary_modality_dropout, multitask_loss, resolve_loss_weights
from experiments.train_placeholder import _classification_metrics, _evaluate, run_placeholder_training, run_training
from experiments.train_placeholder import parse_modalities


DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "SEED-VIG"


class SeedVIGLabelTests(unittest.TestCase):
    def test_perclos_thresholds_map_to_three_ordered_classes(self):
        values = torch.tensor([0.0, 0.35, 0.3501, 0.70, 0.7001, 1.0])

        labels = perclos_to_vigilance_class(values)

        self.assertTrue(torch.equal(labels, torch.tensor([0, 0, 1, 1, 2, 2])))

    def test_binary_perclos_threshold_matches_hmstenet_two_class_setting(self):
        values = torch.tensor([0.0, 0.35, 0.3501, 1.0])

        labels = perclos_to_binary_vigilance_class(values)

        self.assertTrue(torch.equal(labels, torch.tensor([0, 0, 1, 1])))

    def test_ordinal_targets_encode_ordered_vigilance_thresholds(self):
        class_labels = torch.tensor([0, 1, 2])

        ordinal = perclos_to_ordinal_targets(class_labels)

        expected = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        self.assertTrue(torch.equal(ordinal, expected))

    def test_binary_ordinal_targets_have_one_threshold(self):
        class_labels = torch.tensor([0, 1])

        ordinal = perclos_to_ordinal_targets(class_labels, num_classes=2)

        expected = torch.tensor([[0.0], [1.0]])
        self.assertTrue(torch.equal(ordinal, expected))


class SeedVIGPlaceholderDatasetTests(unittest.TestCase):
    def test_synthetic_dataset_returns_unified_multimodal_sequence_sample(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=2,
            windows_per_subject=6,
            sequence_length=4,
            seed=7,
        )

        sample = dataset[0]

        self.assertEqual(sample["subject_id"].item(), 0)
        self.assertEqual(tuple(sample["modalities"]["eeg"].shape), (4, 21, 25))
        self.assertEqual(tuple(sample["modalities"]["eog"].shape), (4, 36))
        self.assertEqual(tuple(sample["targets"]["perclos"].shape), (4,))
        self.assertEqual(sample["targets"]["class"].ndim, 0)
        self.assertEqual(tuple(sample["targets"]["ordinal"].shape), (2,))
        self.assertEqual(sample["modality_mask"]["eeg"].item(), 1.0)
        self.assertEqual(sample["modality_mask"]["eog"].item(), 1.0)
        self.assertEqual(sample["modality_mask"]["ecg"].item(), 0.0)
        self.assertEqual(sample["modality_mask"]["resp"].item(), 0.0)

    def test_sequences_do_not_cross_subject_boundaries(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=2,
            windows_per_subject=5,
            sequence_length=3,
            seed=11,
        )

        subject_ids = [dataset[i]["subject_id"].item() for i in range(len(dataset))]

        self.assertEqual(subject_ids, [0, 0, 0, 1, 1, 1])


class SeedVIGRealDatasetTests(unittest.TestCase):
    def test_discovers_all_real_seed_vig_feature_file_pairs(self):
        pairs = discover_seed_vig_files(DATA_ROOT)

        self.assertEqual(len(pairs), 23)
        first = pairs[0]
        self.assertTrue(first.eeg_path.exists())
        self.assertTrue(first.forehead_eeg_path.exists())
        self.assertTrue(first.eog_path.exists())
        self.assertTrue(first.label_path.exists())

    def test_real_dataset_returns_unified_sequence_sample(self):
        dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=4,
            split="all",
        )

        sample = dataset[0]

        self.assertEqual(tuple(sample["modalities"]["eeg"].shape), (4, 21, 25))
        self.assertEqual(tuple(sample["modalities"]["eog"].shape), (4, 36))
        self.assertEqual(tuple(sample["targets"]["perclos"].shape), (4,))
        self.assertGreaterEqual(sample["targets"]["perclos"].min().item(), 0.0)
        self.assertLessEqual(sample["targets"]["perclos"].max().item(), 1.0)
        self.assertEqual(sample["modality_mask"]["eeg"].item(), 1.0)
        self.assertEqual(sample["modality_mask"]["eog"].item(), 1.0)
        self.assertEqual(sample["window_index"].item(), 0)
        self.assertEqual(sample["session_fold"].item(), 0)
        self.assertIsInstance(sample["experiment_id"], str)

    def test_real_dataset_sequences_do_not_cross_session_fold_boundary(self):
        dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="all",
        )

        for item in dataset.sequence_index:
            self.assertEqual(item.start // 177, (item.start + dataset.sequence_length - 1) // 177)

    def test_real_dataset_summary_reports_expected_experiment_count(self):
        summary = summarize_seed_vig_dataset(DATA_ROOT)

        self.assertEqual(summary["experiments"], 23)
        self.assertEqual(summary["samples_per_experiment"], 885)
        self.assertIn("class_counts", summary)

    def test_within_experiment_train_and_test_splits_do_not_share_session_fold(self):
        train_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="train",
            split_strategy="within_experiment_5fold",
            fold=0,
        )
        test_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="test",
            split_strategy="within_experiment_5fold",
            fold=0,
        )

        train_folds = {item.session_fold for item in train_dataset.sequence_index}
        test_folds = {item.session_fold for item in test_dataset.sequence_index}

        self.assertEqual(test_folds, {0})
        self.assertNotIn(0, train_folds)

    def test_within_experiment_train_val_and_test_splits_are_disjoint(self):
        train_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="train",
            split_strategy="within_experiment_5fold",
            fold=0,
            validation_fold=1,
        )
        val_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="val",
            split_strategy="within_experiment_5fold",
            fold=0,
            validation_fold=1,
        )
        test_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="test",
            split_strategy="within_experiment_5fold",
            fold=0,
            validation_fold=1,
        )

        train_folds = {item.session_fold for item in train_dataset.sequence_index}
        val_folds = {item.session_fold for item in val_dataset.sequence_index}
        test_folds = {item.session_fold for item in test_dataset.sequence_index}

        self.assertEqual(test_folds, {0})
        self.assertEqual(val_folds, {1})
        self.assertFalse(train_folds & val_folds)
        self.assertFalse(train_folds & test_folds)
        self.assertFalse(val_folds & test_folds)

    def test_group_subject_train_and_test_splits_do_not_share_subjects(self):
        train_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="train",
            split_strategy="group_subject",
            fold=0,
        )
        test_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="test",
            split_strategy="group_subject",
            fold=0,
        )

        train_subjects = {
            train_dataset.file_pairs[item.experiment_index].subject_id
            for item in train_dataset.sequence_index
        }
        test_subjects = {
            test_dataset.file_pairs[item.experiment_index].subject_id
            for item in test_dataset.sequence_index
        }

        self.assertTrue(test_subjects)
        self.assertTrue(train_subjects)
        self.assertFalse(train_subjects & test_subjects)

    def test_group_subject_train_val_and_test_splits_are_disjoint(self):
        train_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="train",
            split_strategy="group_subject",
            fold=0,
            validation_fold=1,
        )
        val_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="val",
            split_strategy="group_subject",
            fold=0,
            validation_fold=1,
        )
        test_dataset = SeedVIGFeatureSequenceDataset(
            root_path=DATA_ROOT,
            sequence_length=8,
            split="test",
            split_strategy="group_subject",
            fold=0,
            validation_fold=1,
        )

        train_subjects = {
            train_dataset.file_pairs[item.experiment_index].subject_id
            for item in train_dataset.sequence_index
        }
        val_subjects = {
            val_dataset.file_pairs[item.experiment_index].subject_id
            for item in val_dataset.sequence_index
        }
        test_subjects = {
            test_dataset.file_pairs[item.experiment_index].subject_id
            for item in test_dataset.sequence_index
        }

        self.assertTrue(train_subjects)
        self.assertTrue(val_subjects)
        self.assertTrue(test_subjects)
        self.assertFalse(train_subjects & val_subjects)
        self.assertFalse(train_subjects & test_subjects)
        self.assertFalse(val_subjects & test_subjects)

    def test_seed_vig_inspection_script_reports_dataset_summary(self):
        repo_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "experiments/inspect_seed_vig.py",
                "--data-root",
                str(DATA_ROOT),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("experiments: 23", result.stdout)
        self.assertIn("samples_per_experiment: 885", result.stdout)


class ExtensibleHMSTENetTests(unittest.TestCase):
    def test_channel_frequency_eeg_encoder_returns_temporal_embeddings(self):
        encoder = ChannelFrequencyEEGEncoder(
            channels=21,
            freq_bins=25,
            embedding_dim=32,
            attention_heads=4,
        )
        eeg = torch.randn(2, 4, 21, 25)

        embeddings = encoder(eeg)

        self.assertEqual(tuple(embeddings.shape), (2, 4, 32))
        with self.assertRaises(ValueError):
            encoder(torch.randn(2, 21, 25))

    def test_graph_eeg_encoder_returns_temporal_embeddings(self):
        encoder = GraphEEGEncoder(
            channels=21,
            freq_bins=25,
            embedding_dim=32,
            dropout=0.0,
        )
        eeg = torch.randn(2, 4, 21, 25)

        embeddings = encoder(eeg)

        self.assertEqual(tuple(embeddings.shape), (2, 4, 32))
        adjacency = encoder.normalized_adjacency()
        self.assertEqual(tuple(adjacency.shape), (21, 21))
        self.assertTrue(torch.allclose(adjacency.sum(dim=-1), torch.ones(21), atol=1e-5))
        with self.assertRaises(ValueError):
            encoder(torch.randn(2, 21, 25))

    def test_cnn_eeg_encoder_returns_temporal_embeddings(self):
        encoder = ConvolutionalEEGEncoder(
            channels=21,
            freq_bins=25,
            embedding_dim=32,
            dropout=0.0,
        )
        eeg = torch.randn(2, 4, 21, 25)

        embeddings = encoder(eeg)

        self.assertEqual(tuple(embeddings.shape), (2, 4, 32))
        with self.assertRaises(ValueError):
            encoder(torch.randn(2, 21, 25))

    def test_temporal_delta_gate_encoder_returns_sequence_embeddings(self):
        encoder = TemporalDeltaGateEncoder(
            embedding_dim=32,
            num_layers=1,
            dropout=0.0,
        )
        embeddings = torch.randn(2, 4, 32)

        temporal = encoder(embeddings)

        self.assertEqual(tuple(temporal.shape), (2, 4, 32))
        with self.assertRaises(ValueError):
            encoder(torch.randn(2, 32))

    def test_model_forward_returns_multitask_outputs_for_eeg_eog_batch(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=5,
            sequence_length=4,
            seed=13,
        )
        sample = dataset[0]
        modalities = {
            name: value.unsqueeze(0)
            for name, value in sample["modalities"].items()
            if name in ("eeg", "eog")
        }
        modality_mask = {
            name: value.unsqueeze(0)
            for name, value in sample["modality_mask"].items()
        }
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
        )

        outputs = model(modalities, modality_mask=modality_mask)

        self.assertEqual(tuple(outputs["class_logits"].shape), (1, 3))
        self.assertEqual(tuple(outputs["ordinal_logits"].shape), (1, 2))
        self.assertEqual(tuple(outputs["perclos"].shape), (1, 1))
        self.assertIn("eeg", outputs["fusion_weights"])
        self.assertIn("eog", outputs["fusion_weights"])

    def test_model_forward_supports_channel_frequency_eeg_encoder(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=5,
            sequence_length=4,
            seed=14,
        )
        sample = dataset[0]
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
            eeg_encoder="channel_frequency",
        )

        outputs = model(
            {
                "eeg": sample["modalities"]["eeg"].unsqueeze(0),
                "eog": sample["modalities"]["eog"].unsqueeze(0),
            },
            modality_mask={
                "eeg": sample["modality_mask"]["eeg"].unsqueeze(0),
                "eog": sample["modality_mask"]["eog"].unsqueeze(0),
            },
        )

        self.assertEqual(tuple(outputs["class_logits"].shape), (1, 3))
        self.assertEqual(model.eeg_encoder_name, "channel_frequency")

    def test_model_forward_supports_graph_eeg_encoder_and_delta_gate_temporal_model(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=5,
            sequence_length=4,
            seed=16,
        )
        sample = dataset[0]
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
            eeg_encoder="graph",
            temporal_model="delta_gate",
        )

        outputs = model(
            {
                "eeg": sample["modalities"]["eeg"].unsqueeze(0),
                "eog": sample["modalities"]["eog"].unsqueeze(0),
            },
            modality_mask={
                "eeg": sample["modality_mask"]["eeg"].unsqueeze(0),
                "eog": sample["modality_mask"]["eog"].unsqueeze(0),
            },
        )

        self.assertEqual(tuple(outputs["class_logits"].shape), (1, 3))
        self.assertEqual(model.eeg_encoder_name, "graph")
        self.assertEqual(model.temporal_model_name, "delta_gate")

    def test_model_forward_supports_cnn_eeg_encoder(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=5,
            sequence_length=4,
            seed=17,
        )
        sample = dataset[0]
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
            eeg_encoder="cnn",
        )

        outputs = model(
            {
                "eeg": sample["modalities"]["eeg"].unsqueeze(0),
                "eog": sample["modalities"]["eog"].unsqueeze(0),
            },
            modality_mask={
                "eeg": sample["modality_mask"]["eeg"].unsqueeze(0),
                "eog": sample["modality_mask"]["eog"].unsqueeze(0),
            },
        )

        self.assertEqual(tuple(outputs["class_logits"].shape), (1, 3))
        self.assertEqual(model.eeg_encoder_name, "cnn")

    def test_model_forward_supports_concat_fusion(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=5,
            sequence_length=4,
            seed=18,
        )
        sample = dataset[0]
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
            fusion_mode="concat",
        )

        outputs = model(
            {
                "eeg": sample["modalities"]["eeg"].unsqueeze(0),
                "eog": sample["modalities"]["eog"].unsqueeze(0),
            },
            modality_mask={
                "eeg": sample["modality_mask"]["eeg"].unsqueeze(0),
                "eog": sample["modality_mask"]["eog"].unsqueeze(0),
            },
        )

        self.assertIn("concat", FUSION_MODE_CHOICES)
        self.assertEqual(model.fusion_mode_name, "concat")
        self.assertEqual(tuple(outputs["class_logits"].shape), (1, 3))
        self.assertEqual(tuple(outputs["fusion_weights"]["eeg"].shape), (1, 4))
        self.assertEqual(tuple(outputs["fusion_weights"]["eog"].shape), (1, 4))

    def test_model_forward_supports_eog_only_ablation(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=5,
            sequence_length=4,
            seed=15,
        )
        sample = dataset[0]
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
        )

        outputs = model(
            {"eog": sample["modalities"]["eog"].unsqueeze(0)},
            modality_mask={"eog": sample["modality_mask"]["eog"].unsqueeze(0)},
        )

        self.assertEqual(tuple(outputs["class_logits"].shape), (1, 3))
        self.assertIn("eog", outputs["fusion_weights"])
        self.assertNotIn("eeg", outputs["fusion_weights"])


class TrainingUtilityTests(unittest.TestCase):
    def test_classification_metrics_include_kappa_and_per_class_scores(self):
        predictions = torch.tensor([0, 1, 1, 2, 2, 2])
        targets = torch.tensor([0, 0, 1, 1, 2, 2])

        metrics = _classification_metrics(predictions, targets, num_classes=3)

        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["cohen_kappa"], 0.5)
        self.assertAlmostEqual(metrics["class_0_precision"], 1.0)
        self.assertAlmostEqual(metrics["class_0_recall"], 0.5)
        self.assertAlmostEqual(metrics["class_1_precision"], 0.5)
        self.assertAlmostEqual(metrics["class_1_recall"], 0.5)
        self.assertAlmostEqual(metrics["class_2_precision"], 2 / 3)
        self.assertAlmostEqual(metrics["class_2_recall"], 1.0)

    def test_auxiliary_modality_dropout_masks_eog_but_keeps_eeg_required(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=5,
            sequence_length=4,
            seed=17,
        )
        batch = next(iter(DataLoader(dataset, batch_size=2)))

        dropped = apply_auxiliary_modality_dropout(batch, drop_probability=1.0, modalities=("eog",))

        self.assertTrue(torch.all(dropped["modality_mask"]["eeg"] == 1.0))
        self.assertTrue(torch.all(dropped["modality_mask"]["eog"] == 0.0))
        self.assertTrue(torch.all(dropped["modalities"]["eog"] == 0.0))

    def test_multitask_loss_backpropagates_for_placeholder_batch(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=6,
            sequence_length=4,
            seed=19,
        )
        batch = next(iter(DataLoader(dataset, batch_size=2)))
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
        )

        outputs = model(batch["modalities"], modality_mask=batch["modality_mask"])
        loss, components = multitask_loss(outputs, batch["targets"])
        loss.backward()

        self.assertEqual(loss.ndim, 0)
        self.assertGreater(float(loss.detach()), 0.0)
        self.assertIn("classification", components)
        self.assertIn("ordinal", components)
        self.assertIn("regression", components)
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_multitask_loss_modes_enable_expected_task_heads(self):
        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=6,
            sequence_length=4,
            seed=21,
        )
        batch = next(iter(DataLoader(dataset, batch_size=2)))
        model = ExtensibleHMSTENet(
            eeg_channels=21,
            eeg_freq_bins=25,
            eog_features=36,
            sequence_length=4,
            embedding_dim=32,
            temporal_layers=1,
            attention_heads=4,
        )
        outputs = model(batch["modalities"], modality_mask=batch["modality_mask"])

        classification_loss, classification_components = multitask_loss(
            outputs,
            batch["targets"],
            loss_mode="classification",
        )
        full_loss, full_components = multitask_loss(
            outputs,
            batch["targets"],
            loss_mode="full",
        )

        self.assertEqual(resolve_loss_weights("classification"), (1.0, 0.0, 0.0))
        self.assertEqual(resolve_loss_weights("classification_ordinal"), (1.0, 0.5, 0.0))
        self.assertEqual(resolve_loss_weights("classification_regression"), (1.0, 0.0, 0.5))
        self.assertEqual(resolve_loss_weights("ordinal_regression"), (0.0, 0.5, 0.5))
        self.assertEqual(resolve_loss_weights("regression"), (0.0, 0.0, 1.0))
        self.assertEqual(resolve_loss_weights("full"), (1.0, 0.5, 0.5))
        self.assertAlmostEqual(
            float(classification_loss.detach()),
            float(classification_components["classification"]),
            places=6,
        )
        self.assertGreater(float(full_loss.detach()), float(classification_loss.detach()))
        self.assertIn("ordinal", full_components)
        with self.assertRaises(ValueError):
            resolve_loss_weights("unknown")

    def test_multitask_loss_can_add_pearson_correlation_term(self):
        outputs = {
            "class_logits": torch.tensor([[2.0, 0.0, -1.0], [0.0, 2.0, -1.0]]),
            "ordinal_logits": torch.tensor([[2.0, -2.0], [2.0, 2.0]]),
            "perclos": torch.tensor([[0.2], [0.8]]),
        }
        targets = {
            "class": torch.tensor([0, 1]),
            "ordinal": torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
            "perclos": torch.tensor([0.8, 0.2]),
        }

        base_loss, _ = multitask_loss(outputs, targets, loss_mode="full")
        pearson_loss, components = multitask_loss(
            outputs,
            targets,
            loss_mode="full",
            pearson_weight=0.25,
        )

        self.assertIn("pearson_loss", components)
        self.assertAlmostEqual(float(components["pearson_loss"]), 2.0, places=5)
        self.assertAlmostEqual(float(pearson_loss - base_loss), 0.5, places=5)


class PlaceholderTrainingScriptTests(unittest.TestCase):
    def test_parse_modalities_accepts_comma_separated_ablation_modes(self):
        self.assertEqual(parse_modalities("eeg"), ("eeg",))
        self.assertEqual(parse_modalities("eog"), ("eog",))
        self.assertEqual(parse_modalities("eeg,eog"), ("eeg", "eog"))
        with self.assertRaises(ValueError):
            parse_modalities("ecg")

    def test_placeholder_training_runs_one_epoch_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_placeholder_training(
                epochs=1,
                subjects=2,
                windows_per_subject=6,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                seed=23,
                run_dir=Path(temp_dir) / "synthetic",
            )

        self.assertIn("loss", metrics)
        self.assertIn("classification", metrics)
        self.assertGreater(metrics["loss"], 0.0)

    def test_training_writes_metrics_logs_tensorboard_events_and_early_stops(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "run"

            metrics = run_training(
                data_mode="synthetic",
                epochs=5,
                subjects=1,
                windows_per_subject=6,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                early_stopping_patience=0,
                early_stopping_min_delta=999.0,
                run_dir=run_dir,
                tensorboard=True,
                seed=31,
            )

            metrics_csv = run_dir / "metrics.csv"
            metrics_jsonl = run_dir / "metrics.jsonl"
            event_files = list(run_dir.glob("events.out.tfevents.*"))

            self.assertTrue(metrics["stopped_early"])
            self.assertEqual(metrics["epochs_ran"], 2)
            self.assertTrue(metrics_csv.exists())
            self.assertTrue(metrics_jsonl.exists())
            self.assertGreater(metrics_csv.stat().st_size, 0)
            self.assertGreater(metrics_jsonl.stat().st_size, 0)
            self.assertTrue(event_files)

    def test_training_reports_test_metrics_for_seed_vig_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "seed_vig_eval"

            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                run_dir=run_dir,
                seed=37,
            )

            self.assertIn("test_loss", metrics)
            self.assertIn("val_loss", metrics)
            self.assertIn("test_accuracy", metrics)
            self.assertIn("test_macro_f1", metrics)
            self.assertIn("test_balanced_accuracy", metrics)
            self.assertIn("test_rmse", metrics)
            self.assertEqual(metrics["selection_metric"], "val_loss")
            self.assertTrue((run_dir / "metrics.csv").read_text(encoding="utf-8").startswith("epoch,"))

    def test_training_saves_best_checkpoint_and_reports_its_test_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "seed_vig_best"

            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=2,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                run_dir=run_dir,
                seed=41,
            )

            best_model_path = run_dir / "best_model.pt"
            self.assertTrue(best_model_path.exists())
            self.assertEqual(metrics["best_model_path"], str(best_model_path))
            self.assertIn("best_epoch", metrics)
            self.assertEqual(metrics["selection_metric"], "val_loss")
            self.assertIn("test_loss", metrics)
            self.assertIn("val_loss", metrics)

    def test_binary_label_mode_runs_with_two_class_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                validation_split="val",
                fold=0,
                label_mode="binary",
                run_dir=Path(temp_dir) / "seed_vig_binary",
                seed=42,
            )

        confusion = json.loads(metrics["test_confusion_matrix"])
        self.assertEqual(metrics["label_mode"], "binary")
        self.assertEqual(metrics["num_classes"], 2)
        self.assertEqual(len(confusion), 2)
        self.assertEqual(len(confusion[0]), 2)

    def test_training_runs_eog_only_ablation_on_real_data_subset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                enabled_modalities=("eog",),
                run_dir=Path(temp_dir) / "seed_vig_eog",
                seed=43,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["modalities"], "eog")

    def test_training_runs_classification_only_loss_ablation_on_real_data_subset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                loss_mode="classification",
                run_dir=Path(temp_dir) / "seed_vig_cls",
                seed=45,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["loss_mode"], "classification")
        self.assertEqual(metrics["loss_weights"], "1.0,0.0,0.0")

    def test_training_runs_ordinal_regression_loss_ablation_on_real_data_subset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                loss_mode="ordinal_regression",
                pearson_weight=0.1,
                run_dir=Path(temp_dir) / "seed_vig_ord_reg",
                seed=46,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["loss_mode"], "ordinal_regression")
        self.assertEqual(metrics["loss_weights"], "0.0,0.5,0.5")
        self.assertEqual(metrics["pearson_loss_weight"], 0.1)

    def test_training_runs_regression_only_loss_and_thresholds_predictions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                loss_mode="regression",
                run_dir=Path(temp_dir) / "seed_vig_regression",
                seed=465,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["loss_mode"], "regression")
        self.assertEqual(metrics["loss_weights"], "0.0,0.0,1.0")

    def test_regression_mode_classification_metrics_use_thresholded_perclos(self):
        class FixedRegressionModel(torch.nn.Module):
            def forward(self, modalities, modality_mask=None):
                return {
                    "class_logits": torch.tensor([[0.0, 0.0, 9.0], [9.0, 0.0, 0.0]]),
                    "ordinal_logits": torch.zeros(2, 2),
                    "perclos": torch.tensor([[0.2], [0.5]]),
                    "fusion_weights": {},
                }

        batch = {
            "modalities": {
                "eeg": torch.zeros(2, 4, 21, 25),
                "eog": torch.zeros(2, 4, 36),
            },
            "modality_mask": {
                "eeg": torch.ones(2),
                "eog": torch.ones(2),
            },
            "targets": {
                "class": torch.tensor([0, 1]),
                "ordinal": torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
                "perclos": torch.tensor([0.2, 0.5]),
            },
        }

        metrics = _evaluate(
            FixedRegressionModel(),
            [batch],
            torch.device("cpu"),
            enabled_modalities=("eeg", "eog"),
            loss_mode="regression",
            metric_prefix="test",
            num_classes=3,
            label_mode="three_class",
        )

        self.assertEqual(metrics["test_accuracy"], 1.0)

    def test_training_records_temporal_transformer_disabled_ablation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                temporal_layers=0,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                run_dir=Path(temp_dir) / "seed_vig_no_temporal",
                seed=47,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["temporal_layers"], 0)
        self.assertFalse(metrics["temporal_transformer_enabled"])

    def test_training_records_concat_fusion_ablation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                fusion_mode="concat",
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                run_dir=Path(temp_dir) / "seed_vig_concat_fusion",
                seed=48,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["fusion_mode"], "concat")

    def test_training_records_channel_frequency_eeg_encoder_ablation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                eeg_encoder="channel_frequency",
                run_dir=Path(temp_dir) / "seed_vig_cf_encoder",
                seed=55,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["eeg_encoder"], "channel_frequency")

    def test_training_records_graph_eeg_encoder_and_delta_gate_temporal_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                eeg_encoder="graph",
                temporal_model="delta_gate",
                run_dir=Path(temp_dir) / "seed_vig_graph_delta",
                seed=57,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["eeg_encoder"], "graph")
        self.assertEqual(metrics["temporal_model"], "delta_gate")
        self.assertFalse(metrics["temporal_transformer_enabled"])

    def test_evaluate_checkpoint_restores_graph_delta_gate_concat_model(self):
        from experiments.evaluate_checkpoint import evaluate_checkpoint

        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "seed_vig_graph_delta_concat_eval"
            run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                eval_max_batches=1,
                split="train",
                eval_split="test",
                fold=0,
                eeg_encoder="graph",
                temporal_model="delta_gate",
                fusion_mode="concat",
                run_dir=run_dir,
                seed=59,
            )

            metrics = evaluate_checkpoint(
                run_dir=run_dir,
                data_root=DATA_ROOT,
                batch_size=2,
                fold=0,
                eval_max_batches=1,
            )

        self.assertIn("test_accuracy", metrics)
        self.assertEqual(metrics["eeg_encoder"], "graph")
        self.assertEqual(metrics["temporal_model"], "delta_gate")
        self.assertEqual(metrics["fusion_mode"], "concat")

    def test_seed_vig_training_runs_one_epoch_on_real_data_subset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_training(
                data_mode="seed_vig",
                data_root=DATA_ROOT,
                epochs=1,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                attention_heads=4,
                max_batches=1,
                seed=29,
                run_dir=Path(temp_dir) / "seed_vig",
            )

        self.assertIn("loss", metrics)
        self.assertGreater(metrics["loss"], 0.0)

    def test_placeholder_training_script_runs_from_repository_root(self):
        repo_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "experiments/train_placeholder.py",
                "--epochs",
                "1",
                "--subjects",
                "1",
                "--windows-per-subject",
                "5",
                "--sequence-length",
                "4",
                "--batch-size",
                "2",
                "--embedding-dim",
                "16",
                "--attention-heads",
                "4",
                "--temporal-layers",
                "0",
                "--run-dir",
                str(Path(tempfile.gettempdir()) / "hmstenet_test_synthetic"),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("loss:", result.stdout)
        self.assertIn("temporal_layers: 0.000000", result.stdout)
        self.assertIn("temporal_transformer_enabled: False", result.stdout)

    def test_seed_vig_training_script_runs_from_repository_root(self):
        repo_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "experiments/train_placeholder.py",
                "--data-mode",
                "seed_vig",
                "--data-root",
                str(DATA_ROOT),
                "--epochs",
                "1",
                "--sequence-length",
                "4",
                "--batch-size",
                "2",
                "--embedding-dim",
                "16",
                "--attention-heads",
                "4",
                "--temporal-layers",
                "0",
                "--max-batches",
                "1",
                "--run-dir",
                str(Path(tempfile.gettempdir()) / "hmstenet_test_seed_vig"),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("loss:", result.stdout)


class FoldSummaryScriptTests(unittest.TestCase):
    def test_fold_summary_derives_kappa_and_per_class_metrics_from_confusion_matrix(self):
        from experiments.summarize_folds import load_latest_metrics

        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "seed_vig_baseline_best_f0"
            run_dir.mkdir()
            with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "test_accuracy": 0.0,
                            "test_confusion_matrix": json.dumps(
                                [[1, 1, 0], [0, 1, 1], [0, 0, 2]]
                            ),
                        }
                    )
                    + "\n"
                )

            metrics = load_latest_metrics(run_dir)

        self.assertAlmostEqual(metrics["test_cohen_kappa"], 0.5)
        self.assertAlmostEqual(metrics["test_class_0_recall"], 0.5)
        self.assertAlmostEqual(metrics["test_class_2_precision"], 2 / 3)

    def test_baseline_feature_flattening_concats_eeg_and_eog_sequences(self):
        from experiments.train_baselines import flatten_baseline_batch

        dataset = SyntheticSeedVIGSequenceDataset(
            subjects=1,
            windows_per_subject=6,
            sequence_length=4,
            seed=49,
        )
        batch = next(iter(DataLoader(dataset, batch_size=2)))

        features, class_targets, perclos_targets = flatten_baseline_batch(
            batch,
            enabled_modalities=("eeg", "eog"),
        )

        expected_dim = 4 * 21 * 25 + 4 * 36
        self.assertEqual(tuple(features.shape), (2, expected_dim))
        self.assertEqual(tuple(class_targets.shape), (2,))
        self.assertEqual(tuple(perclos_targets.shape), (2,))

    def test_mlp_baseline_runs_one_epoch_on_synthetic_data(self):
        from experiments.train_baselines import run_baseline

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_baseline(
                model_name="mlp",
                data_mode="synthetic",
                epochs=1,
                subjects=2,
                windows_per_subject=7,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                max_batches=1,
                eval_max_batches=1,
                run_dir=Path(temp_dir) / "baseline_mlp",
                seed=51,
            )

        self.assertEqual(metrics["baseline_model"], "mlp")
        self.assertIn("test_accuracy", metrics)
        self.assertIn("test_macro_f1", metrics)
        self.assertIn("test_pearson", metrics)

    def test_mlp_baseline_regression_target_thresholds_perclos(self):
        from experiments.train_baselines import run_baseline

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_baseline(
                model_name="mlp",
                data_mode="synthetic",
                epochs=1,
                subjects=2,
                windows_per_subject=7,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                max_batches=1,
                eval_max_batches=1,
                run_dir=Path(temp_dir) / "baseline_mlp_regression",
                seed=52,
                target="regression",
            )

        self.assertEqual(metrics["baseline_model"], "mlp")
        self.assertEqual(metrics["baseline_target"], "regression")
        self.assertIn("test_accuracy", metrics)
        self.assertIn("test_pearson", metrics)

    def test_random_forest_baseline_regression_target_runs_on_synthetic_data(self):
        from experiments.train_baselines import run_baseline

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_baseline(
                model_name="random_forest",
                data_mode="synthetic",
                subjects=2,
                windows_per_subject=7,
                sequence_length=4,
                batch_size=2,
                max_batches=1,
                eval_max_batches=1,
                random_forest_estimators=2,
                random_forest_max_depth=2,
                random_forest_max_features="sqrt",
                run_dir=Path(temp_dir) / "baseline_rf_regression",
                seed=54,
                target="regression",
            )

        self.assertEqual(metrics["baseline_model"], "random_forest")
        self.assertEqual(metrics["baseline_target"], "regression")
        self.assertEqual(metrics["random_forest_max_depth"], 2)
        self.assertEqual(metrics["random_forest_max_features"], "sqrt")
        self.assertIn("test_mae", metrics)

    def test_ridge_baseline_regression_target_runs_on_synthetic_data(self):
        from experiments.train_baselines import run_baseline

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_baseline(
                model_name="ridge",
                data_mode="synthetic",
                subjects=2,
                windows_per_subject=7,
                sequence_length=4,
                batch_size=2,
                max_batches=1,
                eval_max_batches=1,
                run_dir=Path(temp_dir) / "baseline_ridge_regression",
                seed=55,
                target="regression",
            )

        self.assertEqual(metrics["baseline_model"], "ridge")
        self.assertEqual(metrics["baseline_target"], "regression")
        self.assertIn("test_rmse", metrics)

    def test_gru_baseline_runs_one_epoch_on_synthetic_data(self):
        from experiments.train_baselines import run_baseline

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_baseline(
                model_name="gru",
                data_mode="synthetic",
                epochs=1,
                subjects=2,
                windows_per_subject=7,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                max_batches=1,
                eval_max_batches=1,
                run_dir=Path(temp_dir) / "baseline_gru",
                seed=53,
            )

        self.assertEqual(metrics["baseline_model"], "gru")
        self.assertIn("test_accuracy", metrics)
        self.assertIn("test_macro_f1", metrics)
        self.assertIn("test_pearson", metrics)

    def test_baseline_training_script_runs_from_repository_root(self):
        repo_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "experiments/train_baselines.py",
                "--model",
                "mlp",
                "--data-mode",
                "synthetic",
                "--epochs",
                "1",
                "--subjects",
                "1",
                "--windows-per-subject",
                "6",
                "--sequence-length",
                "4",
                "--batch-size",
                "2",
                "--embedding-dim",
                "16",
                "--max-batches",
                "1",
                "--eval-max-batches",
                "1",
                "--run-dir",
                str(Path(tempfile.gettempdir()) / "hmstenet_test_baseline_mlp"),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("baseline_model: mlp", result.stdout)
        self.assertIn("test_accuracy:", result.stdout)

    def test_delta_tcn_baseline_runs_one_epoch_on_synthetic_data(self):
        from experiments.train_baselines import run_baseline

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_baseline(
                model_name="delta_tcn",
                data_mode="synthetic",
                epochs=1,
                subjects=2,
                windows_per_subject=7,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                max_batches=1,
                eval_max_batches=1,
                run_dir=Path(temp_dir) / "baseline_delta_tcn",
                seed=56,
            )

        self.assertEqual(metrics["baseline_model"], "delta_tcn")
        self.assertIn("test_accuracy", metrics)
        self.assertIn("test_pearson", metrics)

    def test_ablation_suite_lists_core_paper_variants(self):
        from experiments.ablation_suite import make_ablation_specs

        specs = make_ablation_specs()

        expected = {
            "full_model",
            "no_temporal_transformer",
            "delta_gate",
            "eeg_only",
            "eog_only",
            "no_modality_dropout",
            "concat_fusion",
            "concat_regression",
            "no_ordinal_head",
            "no_classification_head",
            "random_forest",
            "delta_tcn",
            "repaired_hmstenet",
        }
        self.assertEqual(expected, set(specs))
        self.assertEqual(specs["no_temporal_transformer"]["args"]["temporal_layers"], 0)
        self.assertEqual(specs["delta_gate"]["args"]["temporal_model"], "delta_gate")
        self.assertEqual(specs["concat_fusion"]["args"]["fusion_mode"], "concat")
        self.assertEqual(specs["concat_regression"]["args"]["loss_mode"], "regression")
        self.assertEqual(specs["no_ordinal_head"]["args"]["loss_mode"], "classification_regression")
        self.assertEqual(specs["no_classification_head"]["args"]["loss_mode"], "ordinal_regression")
        self.assertEqual(specs["delta_tcn"]["runner"], "baseline")

    def test_ablation_suite_adds_split_strategy_to_non_default_run_dirs(self):
        from experiments.ablation_suite import build_command, make_ablation_specs

        specs = make_ablation_specs()
        args = Namespace(
            data_root=DATA_ROOT,
            run_root=Path(tempfile.gettempdir()) / "hmstenet_runs",
            repaired_run_root=Path(tempfile.gettempdir()) / "hmstenet_repaired_runs",
            epochs=1,
            sequence_length=8,
            batch_size=16,
            embedding_dim=64,
            attention_heads=4,
            fusion_mode="weighted_sum",
            eog_dropout=0.2,
            pearson_loss_weight=0.1,
            learning_rate=1e-3,
            seed=0,
            max_batches=None,
            eval_max_batches=None,
            split_strategy="group_subject",
            validation_fold=None,
            label_mode="three_class",
            random_forest_estimators=200,
            early_stopping_patience=5,
            early_stopping_min_delta=0.0001,
            device="cpu",
            tensorboard=False,
        )

        command = build_command(specs["delta_gate"], args, fold=0)

        self.assertIn("paper_delta_gate_group_subject_f0", " ".join(str(part) for part in command))

        args.split_strategy = "within_experiment_5fold"
        command = build_command(specs["delta_gate"], args, fold=0)

        self.assertIn("paper_delta_gate_f0", " ".join(str(part) for part in command))

    def test_binary_mlp_baseline_runs_one_epoch_on_synthetic_data(self):
        from experiments.train_baselines import run_baseline

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = run_baseline(
                model_name="mlp",
                data_mode="synthetic",
                epochs=1,
                subjects=2,
                windows_per_subject=7,
                sequence_length=4,
                batch_size=2,
                embedding_dim=16,
                max_batches=1,
                eval_max_batches=1,
                label_mode="binary",
                run_dir=Path(temp_dir) / "baseline_mlp_binary",
                seed=54,
            )

        confusion = json.loads(metrics["test_confusion_matrix"])
        self.assertEqual(metrics["label_mode"], "binary")
        self.assertEqual(metrics["num_classes"], 2)
        self.assertEqual(len(confusion), 2)

    def test_summarizes_fold_metrics_as_mean_and_std(self):
        from experiments.summarize_folds import summarize_fold_runs

        with tempfile.TemporaryDirectory() as temp_dir:
            run_root = Path(temp_dir)
            values = [
                {"test_accuracy": 0.70, "test_macro_f1": 0.60, "test_rmse": 0.10, "best_epoch": 2},
                {"test_accuracy": 0.80, "test_macro_f1": 0.70, "test_rmse": 0.20, "best_epoch": 4},
                {"test_accuracy": 0.90, "test_macro_f1": 0.80, "test_rmse": 0.30, "best_epoch": 6},
            ]
            run_dirs = []
            for fold, metrics in enumerate(values):
                run_dir = run_root / f"seed_vig_baseline_best_f{fold}"
                run_dir.mkdir()
                with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
                    handle.write(json.dumps({"test_accuracy": 0.0}) + "\n")
                    handle.write(json.dumps(metrics) + "\n")
                run_dirs.append(run_dir)

            summary = summarize_fold_runs(run_dirs, metrics=("test_accuracy", "test_macro_f1", "test_rmse"))

        self.assertEqual(summary["fold_count"], 3)
        self.assertAlmostEqual(summary["metrics"]["test_accuracy"]["mean"], 0.80)
        self.assertAlmostEqual(summary["metrics"]["test_accuracy"]["std"], 0.08164965809277262)
        self.assertAlmostEqual(summary["metrics"]["test_macro_f1"]["mean"], 0.70)
        self.assertAlmostEqual(summary["metrics"]["test_rmse"]["mean"], 0.20)

    def test_fold_summary_script_reports_missing_runs_without_crashing(self):
        repo_root = Path(__file__).resolve().parents[1]

        with tempfile.TemporaryDirectory() as temp_dir:
            run_root = Path(temp_dir)
            run_dir = run_root / "seed_vig_baseline_best_f0"
            run_dir.mkdir()
            with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"test_accuracy": 0.75, "test_macro_f1": 0.74}) + "\n")

            result = subprocess.run(
                [
                    sys.executable,
                    "experiments/summarize_folds.py",
                    "--run-root",
                    str(run_root),
                    "--prefix",
                    "seed_vig_baseline_best_f",
                    "--folds",
                    "0",
                    "1",
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Found folds: 1", result.stdout)
        self.assertIn("Missing runs:", result.stdout)
        self.assertIn("test_accuracy", result.stdout)

    def test_fold_summary_prefers_final_metrics_over_best_checkpoint(self):
        from experiments.summarize_folds import load_latest_metrics

        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "seed_vig_baseline_best_f0"
            run_dir.mkdir()
            with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"val_accuracy": 0.10, "val_loss": 2.0}) + "\n")
            with (run_dir / "final_metrics.json").open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"test_accuracy": 0.80, "test_loss": 0.6, "best_epoch": 4}))
            torch.save(
                {
                    "epoch": 3,
                    "metrics": {
                        "val_accuracy": 0.90,
                        "val_loss": 0.5,
                        "best_epoch": 3,
                    },
                },
                run_dir / "best_model.pt",
            )

            metrics = load_latest_metrics(run_dir)

        self.assertAlmostEqual(metrics["test_accuracy"], 0.80)
        self.assertAlmostEqual(metrics["test_loss"], 0.6)
        self.assertEqual(metrics["best_epoch"], 4)

    def test_fold_summary_falls_back_to_best_checkpoint_metrics(self):
        from experiments.summarize_folds import load_latest_metrics

        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "seed_vig_baseline_best_f0"
            run_dir.mkdir()
            with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"val_accuracy": 0.10, "val_loss": 2.0}) + "\n")
            torch.save(
                {
                    "epoch": 3,
                    "metrics": {
                        "val_accuracy": 0.90,
                        "val_loss": 0.5,
                        "best_epoch": 3,
                    },
                },
                run_dir / "best_model.pt",
            )

            metrics = load_latest_metrics(run_dir)

        self.assertAlmostEqual(metrics["val_accuracy"], 0.90)
        self.assertAlmostEqual(metrics["val_loss"], 0.5)
        self.assertEqual(metrics["best_epoch"], 3)


if __name__ == "__main__":
    unittest.main()
