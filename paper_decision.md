# Paper Decision Notes

Source note: this summary was generated after restoring the overwritten
`paper_*` within-experiment runs and after moving cross-subject runs into
independent `_group_subject_` directories. Metrics are read from
`final_metrics.json` when present, with `metrics.jsonl` used only as a fallback.

## Within-Experiment 5-Fold Protocol

| Variant | Folds | Acc | Macro-F1 | Bal Acc | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_model | 5 | 0.7244 +/- 0.0459 | 0.7310 +/- 0.0342 | 0.7296 +/- 0.0246 | 0.1109 +/- 0.0104 | 0.1457 +/- 0.0143 | 0.8339 +/- 0.0575 |
| no_temporal_transformer | 5 | 0.7360 +/- 0.0715 | 0.7478 +/- 0.0622 | 0.7553 +/- 0.0513 | 0.1236 +/- 0.0119 | 0.1604 +/- 0.0162 | 0.8207 +/- 0.0497 |
| delta_gate | 5 | 0.7572 +/- 0.0474 | 0.7610 +/- 0.0461 | 0.7640 +/- 0.0417 | 0.1021 +/- 0.0131 | 0.1393 +/- 0.0166 | 0.8491 +/- 0.0461 |
| eeg_only | 5 | 0.7477 +/- 0.0630 | 0.7461 +/- 0.0662 | 0.7490 +/- 0.0608 | 0.1100 +/- 0.0076 | 0.1477 +/- 0.0097 | 0.8305 +/- 0.0444 |
| eog_only | 5 | 0.6406 +/- 0.0500 | 0.6233 +/- 0.0484 | 0.6439 +/- 0.0477 | 0.1592 +/- 0.0193 | 0.2188 +/- 0.0289 | 0.5859 +/- 0.0971 |
| no_modality_dropout | 5 | 0.7263 +/- 0.0473 | 0.7289 +/- 0.0403 | 0.7236 +/- 0.0348 | 0.1091 +/- 0.0076 | 0.1450 +/- 0.0095 | 0.8390 +/- 0.0417 |
| no_ordinal_head | 5 | 0.7358 +/- 0.0587 | 0.7401 +/- 0.0538 | 0.7347 +/- 0.0512 | 0.1071 +/- 0.0107 | 0.1424 +/- 0.0146 | 0.8399 +/- 0.0532 |
| no_classification_head | 5 | 0.3491 +/- 0.0872 | 0.2894 +/- 0.0578 | 0.3013 +/- 0.0749 | 0.1059 +/- 0.0103 | 0.1387 +/- 0.0134 | 0.8553 +/- 0.0447 |
| random_forest | 5 | 0.7749 +/- 0.0877 | 0.7820 +/- 0.0757 | 0.7791 +/- 0.0691 | 0.1561 +/- 0.0251 | 0.2030 +/- 0.0205 | 0.7963 +/- 0.0931 |
| delta_tcn | 5 | 0.7319 +/- 0.0399 | 0.7341 +/- 0.0362 | 0.7296 +/- 0.0414 | 0.1177 +/- 0.0120 | 0.1643 +/- 0.0179 | 0.7928 +/- 0.0367 |
| repaired_hmstenet | 5 | 0.6637 +/- 0.0304 | 0.6508 +/- 0.0347 | 0.6659 +/- 0.0291 | 0.2292 +/- 0.0207 | 0.3097 +/- 0.0184 | 0.5706 +/- 0.0535 |

## Group-Subject Protocol

| Variant | Folds | Acc | Macro-F1 | Bal Acc | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| delta_gate | 5 | 0.4732 +/- 0.0354 | 0.4467 +/- 0.0703 | 0.4947 +/- 0.0397 | 0.2033 +/- 0.0413 | 0.2679 +/- 0.0400 | 0.5921 +/- 0.1456 |
| no_classification_head | 5 | 0.3668 +/- 0.0338 | 0.2957 +/- 0.0307 | 0.3543 +/- 0.0345 | 0.1975 +/- 0.0483 | 0.2529 +/- 0.0488 | 0.5735 +/- 0.1800 |
| random_forest | 5 | 0.5202 +/- 0.1209 | 0.4854 +/- 0.1426 | 0.5061 +/- 0.1196 | 0.2406 +/- 0.0493 | 0.2930 +/- 0.0550 | 0.5195 +/- 0.1292 |
| repaired_hmstenet | 5 | 0.6168 +/- 0.0837 | 0.5922 +/- 0.0708 | 0.6145 +/- 0.0570 | 0.2415 +/- 0.0471 | 0.3182 +/- 0.0559 | 0.5123 +/- 0.1148 |

## Recommendation

Use `delta_gate` full multitask as the paper's main model if the story
prioritizes continuous PERCLOS/vigilance estimation while keeping usable
classification. It gives the best balanced continuous-estimation/classification
tradeoff under the within-experiment protocol and the strongest cross-subject
Pearson among the compared cross-subject variants.

Treat `no_classification_head` as a regression-only ablation. It has the best
within-experiment Pearson and the best cross-subject MAE/RMSE, but its
classification metrics collapse, so it should not be presented as the main
fatigue-state model.

Treat `repaired_hmstenet` as a classification-oriented baseline. It is strongest
on cross-subject classification, but it is much weaker for continuous vigilance
estimation, especially MAE, RMSE, and Pearson.

The paper should be positioned as continuous PERCLOS/vigilance estimation with
EEG-EOG multitask temporal modeling. Classification is an auxiliary task and an
interpretability/evaluation companion, while Pearson, RMSE, and MAE are the
primary metrics.
