# HMSE-TENet

## Introduction 

This paper proposes a hierarchical multi-scale topology-enhanced network (HMS-TENet).In this network, the topological relationships between EEG channels are investigated by means of a topological self-aware attention module, and the attention weights are generated from the topological relationships.Then the EEG and EOG features are fused in the split-band fusion module, in which it combines the split-band fusion fusion method proposed in this paper to fuse the features of EOG with the features of different frequency bands of EEG respectively.For fusing features, more effective features are obtained by using different scales of receptive fields and sampling sizes on hierarchical multiscale modules.Finally, the final feature extraction is performed in the residual network module then selected to perform classification and regression tasks.
![img.png](img.png)
## Requirements
In this folder path, use the CMD command to the terminal, (if it is a virtual environment, please switch first), and then execute the following code to install the dependency package.
```
pip install -r requirements.txt
```
It contains the following five packages.

* numpy==1.26.2
* python==3.9.18
* scipy==1.7.3
* torch==1.8.2

The current tested local environment is the `torch` conda environment with PyTorch 2.6 and SciPy installed for `.mat` loading:

```bash
conda run -n torch python -m pip install scipy
```

## File and folder contents

* **model.network** : Contains the definition of the network structure of the HMS-TENet network

## Current scaffold for SEED-VIG EEG+EOG extension

This fork keeps the original HMS-TENet files and adds a pipeline for the planned SEED-VIG EEG+EOG work.

Added pieces:

* **model.data_processing.SyntheticSeedVIGSequenceDataset**: SEED-VIG-shaped synthetic samples for development before real data is placed locally.
* **model.data_processing.SeedVIGFeatureSequenceDataset**: real SEED-VIG feature loader for `EEG_Feature_2Hz`, `Forehead_EEG`, `EOG_Feature`, and `perclos_labels`.
* **model.flexible_network.ExtensibleHMSTENet**: an HMS-TENet-inspired EEG+EOG model with sequence input, optional modality masks, and multi-task outputs.
* **model.training_utils**: auxiliary-modality dropout and classification/ordinal/regression loss helpers.
* **experiments.train_placeholder**: smoke training on synthetic or real SEED-VIG data.
* **experiments.inspect_seed_vig**: local SEED-VIG pairing, shape, and class-distribution inspection.

Run the placeholder training with:

```bash
conda run -n torch python experiments/train_placeholder.py --epochs 1
```

Inspect the copied real SEED-VIG data with:

```bash
conda run -n torch python experiments/inspect_seed_vig.py --data-root ..\data\SEED-VIG
```

Run a one-batch real-data smoke training pass with the planned SEED-VIG 5-fold split:

```bash
conda run -n torch python experiments/train_placeholder.py --data-mode seed_vig --data-root ..\data\SEED-VIG --epochs 1 --sequence-length 8 --batch-size 4 --max-batches 1 --eval-max-batches 1 --split train --eval-split test --fold 0
```

Run a longer real-data training pass with logs, TensorBoard, and early stopping:

```bash
conda run -n torch python experiments/train_placeholder.py --data-mode seed_vig --data-root ..\data\SEED-VIG --epochs 20 --sequence-length 8 --batch-size 16 --embedding-dim 64 --attention-heads 4 --split train --eval-split test --fold 0 --run-dir runs\seed_vig_baseline --tensorboard --early-stopping-patience 5 --early-stopping-min-delta 0.0001
```

For SEED-VIG, `split=train --eval-split test --fold K` trains on four session folds and evaluates on the held-out session fold `K`, without crossing experiment or fold boundaries. Logged test metrics include `test_accuracy`, `test_macro_f1`, `test_balanced_accuracy`, `test_mae`, `test_rmse`, `test_pearson`, and `test_confusion_matrix`.
The best checkpoint is saved as `best_model.pt` in the run directory. The final terminal output reloads this checkpoint and reports its test metrics, so early-stopped runs do not report the last epoch by mistake.

Launch TensorBoard:

```bash
conda run -n torch tensorboard --logdir runs
```

Summarize five SEED-VIG folds after `f0` to `f4` have finished:

```bash
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix seed_vig_baseline_best_f --folds 0 1 2 3 4
```

The summary script prefers each run's `best_model.pt` checkpoint metrics, then falls back to the last row in `metrics.jsonl` or `metrics.csv`.

Run tests with:

```bash
conda run -n torch python -m unittest tests.test_seed_vig_pipeline -v
```

The real SEED-VIG data loader exposes EEG as `[T, 21, 25]`, EOG as `[T, 36]`, PERCLOS as `[T]`, plus `subject_id`, `experiment_id`, session metadata, and a `modality_mask` so later MPD-DF or self-collected ECG/respiration modalities can be added without changing the training loop.



