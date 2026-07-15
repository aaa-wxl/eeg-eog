# Paper Decision Notes

更新时间：2026-07-15

## Final Framing

Use continuous PERCLOS/vigilance estimation as the primary task. SEED-VIG provides continuous PERCLOS labels; the three-class labels used in this project are threshold-derived evaluation labels.

The final paper should not be framed as a novel classification network. A safer EI-conference framing is:

> EEG-EOG multimodal fusion and short-temporal Transformer modeling for continuous driving vigilance estimation on SEED-VIG.

## Main Model

Final main model:

- EEG/EOG official preprocessed features, not raw EEG
- `sequence_length=8`
- `embedding_dim=64`
- `fusion_mode=concat`
- `temporal_layers=1`
- `loss_mode=regression`
- loss: Smooth L1 PERCLOS regression
- classification metrics: thresholded from predicted PERCLOS

## Main Comparison

| Variant | Folds | Acc | Macro-F1 | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| random_forest | 5 | **0.7749 +/- 0.0877** | **0.7820 +/- 0.0757** | 0.1561 +/- 0.0251 | 0.2030 +/- 0.0205 | 0.7963 +/- 0.0931 |
| repaired_hmstenet | 5 | 0.6637 +/- 0.0304 | 0.6508 +/- 0.0347 | 0.2292 +/- 0.0207 | 0.3097 +/- 0.0184 | 0.5706 +/- 0.0535 |
| concat_regression_clean | 5 | 0.7480 +/- 0.0668 | 0.7591 +/- 0.0594 | **0.0996 +/- 0.0149** | **0.1346 +/- 0.0174** | **0.8639 +/- 0.0468** |

Decision: keep this table only as historical context. The `random_forest` row is a classification baseline whose continuous estimate is class-mapped, so it is not the cleanest comparison for the regression-framed paper.

## Regression Baseline Comparison

| Variant | Folds | Acc | Macro-F1 | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| ridge_regression | 5 | 0.7653 +/- 0.0406 | 0.7650 +/- 0.0511 | 0.1056 +/- 0.0069 | 0.1360 +/- 0.0093 | 0.8575 +/- 0.0393 |
| random_forest_regression | 5 | **0.7698 +/- 0.0972** | **0.7766 +/- 0.0841** | **0.0925 +/- 0.0201** | **0.1226 +/- 0.0214** | **0.8866 +/- 0.0561** |
| mlp_regression | 5 | 0.6959 +/- 0.0354 | 0.6954 +/- 0.0465 | 0.1218 +/- 0.0152 | 0.1727 +/- 0.0208 | 0.7933 +/- 0.0507 |
| gru_regression | 5 | 0.7404 +/- 0.0175 | 0.7412 +/- 0.0216 | 0.1076 +/- 0.0078 | 0.1563 +/- 0.0113 | 0.8059 +/- 0.0442 |
| delta_tcn_regression | 5 | 0.7403 +/- 0.0582 | 0.7483 +/- 0.0503 | 0.1066 +/- 0.0147 | 0.1500 +/- 0.0143 | 0.8207 +/- 0.0581 |
| concat_regression_clean | 5 | 0.7480 +/- 0.0668 | 0.7591 +/- 0.0594 | 0.0996 +/- 0.0149 | 0.1346 +/- 0.0174 | 0.8639 +/- 0.0468 |

Decision: do not claim the Transformer model beats all baselines. Random Forest regression is strongest within the session split. The defensible paper claim is narrower: the proposed framework is the strongest deep temporal baseline among MLP/GRU/Delta-TCN and provides a controlled analysis of EEG-EOG fusion, temporal context, and regression framing. Random Forest regression should be reported as a strong non-deep baseline and discussed as evidence that SEED-VIG official features contain highly exploitable hand-crafted structure.

## Regression-Only Ablations

| Variant | Folds | Acc | Macro-F1 | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| regression_weighted_sum | 5 | 0.7526 +/- 0.0538 | 0.7607 +/- 0.0457 | **0.0978 +/- 0.0109** | 0.1356 +/- 0.0140 | 0.8577 +/- 0.0428 |
| regression_no_temporal | 5 | 0.7324 +/- 0.0791 | 0.7422 +/- 0.0705 | 0.1018 +/- 0.0197 | 0.1377 +/- 0.0237 | 0.8510 +/- 0.0603 |
| concat_regression_clean | 5 | 0.7480 +/- 0.0668 | 0.7591 +/- 0.0594 | 0.0996 +/- 0.0149 | 0.1346 +/- 0.0174 | **0.8639 +/- 0.0468** |
| regression_temporal_l2 | 5 | 0.7678 +/- 0.0634 | 0.7733 +/- 0.0587 | 0.0966 +/- 0.0181 | **0.1344 +/- 0.0250** | 0.8572 +/- 0.0519 |
| regression_temporal_l4 | 5 | 0.7620 +/- 0.0703 | 0.7703 +/- 0.0610 | 0.0973 +/- 0.0188 | 0.1354 +/- 0.0254 | 0.8571 +/- 0.0566 |
| regression_eeg_only | 5 | **0.7690 +/- 0.0643** | **0.7744 +/- 0.0586** | 0.0995 +/- 0.0176 | 0.1386 +/- 0.0252 | 0.8462 +/- 0.0720 |
| regression_eog_only | 5 | 0.5618 +/- 0.0966 | 0.5074 +/- 0.1106 | 0.1723 +/- 0.0254 | 0.2266 +/- 0.0314 | 0.5204 +/- 0.1477 |

Decision:

- Keep concat + 1-layer Transformer as the main model because it has the best Pearson and nearly best RMSE with fewer parameters than 2/4 layers.
- Do not claim concat dominates weighted-sum. The fair wording is that concat preserves modality-specific features and gives the best correlation, while weighted-sum has slightly lower MAE.
- Do not claim deeper Transformers improve the model. The 2-layer and 4-layer variants are similar but heavier.
- Use EEG-only/EOG-only to defend against the “EOG reconstructs PERCLOS” critique.

## Window-Length Ablation

| Variant | Folds | Acc | Macro-F1 | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| regression_t1 | 5 | 0.7344 +/- 0.0537 | 0.7491 +/- 0.0401 | 0.1027 +/- 0.0122 | 0.1394 +/- 0.0153 | 0.8539 +/- 0.0482 |
| regression_t4 | 5 | **0.7544 +/- 0.0598** | **0.7612 +/- 0.0541** | **0.0983 +/- 0.0152** | 0.1358 +/- 0.0211 | 0.8559 +/- 0.0565 |
| concat_regression_clean_t8 | 5 | 0.7480 +/- 0.0668 | 0.7591 +/- 0.0594 | 0.0996 +/- 0.0149 | **0.1346 +/- 0.0174** | **0.8639 +/- 0.0468** |
| regression_t16 | 5 | 0.7449 +/- 0.0758 | 0.7542 +/- 0.0643 | 0.0994 +/- 0.0170 | 0.1388 +/- 0.0213 | 0.8446 +/- 0.0581 |

Decision: report T=8 as the main window because it has the best Pearson and RMSE. Do not overclaim temporal context; T=1/T4 are close, and T=16 does not improve the result.

## Cross-Subject Result

| Variant | Folds | Acc | Macro-F1 | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| regression_group_subject | 5 | 0.5281 +/- 0.1303 | 0.5031 +/- 0.1459 | 0.1933 +/- 0.0429 | 0.2564 +/- 0.0428 | 0.5849 +/- 0.1591 |

Decision: report this as a limitation. Cross-subject generalization is still weak and should not be used as the main selling point.

## Experiment Chapter Outline

1. Protocol: SEED-VIG, official EEG/EOG features, continuous PERCLOS as the primary label, threshold-derived classification as secondary evaluation.
2. Main comparison: pure regression baselines, including Ridge, Random Forest regression, MLP, GRU, Delta-TCN, and the final concat regression model.
3. Modality ablation: EEG-only, EOG-only, EEG+EOG.
4. Fusion and temporal ablation: weighted-sum vs concat, T=1/4/8/16, and no temporal vs 1/2/4 Transformer layers.
5. Cross-subject analysis: report the drop plainly as the main limitation.
6. Limitations: EOG-PERCLOS correlation, threshold choice, short sequence length, and subject shift.
