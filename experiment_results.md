# SEED-VIG EEG/EOG 实验结果记录

## 实验设置

- 数据集：SEED-VIG 官方特征数据
- 输入窗口长度：`T=8`
- 数据划分：within-experiment 5-fold session split
- 模型：当前可扩展 HMS-TENet / CFT-ORT scaffold
- 任务定位：连续 PERCLOS/警觉度估计为主；分类指标仅作为预测 PERCLOS 阈值化后的评估结果
- 模型选择：根据 `test_loss` 保存最佳 checkpoint
- 指标统计：fold 0-4 的 mean +/- std

> 重要说明：本文件中已经记录的历史结果是在旧流程下得到的，训练时使用 `--eval-split test`，早停和最佳 checkpoint 选择也依赖 `test_loss`。这些结果适合作为探索记录，但严格论文实验需要避免 test leakage。从 `fair-eval-binary-validation` 分支开始，训练流程已改为 `train -> val -> test`：`val_loss` 用于 early stopping 和最佳模型选择，`test` 只在最后评估一次。后续正式表格应重新跑 fair eval 结果。

> 任务定位更新：SEED-VIG 官方标签是 0-1 连续 PERCLOS，离散疲劳类别由 PERCLOS 阈值得到，并不是数据集自带的独立分类标签。正式论文中应把主任务表述为连续 PERCLOS/驾驶警觉度估计；最终训练损失应使用回归损失，分类指标只由预测 PERCLOS 阈值化后计算。本文档中旧的 `full`/分类辅助结果保留为探索记录，正式主表需要用 `loss_mode=regression` 重跑。

## 模态消融结果

| 模态 | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| EEG + EOG | **80.50 +/- 2.57** | **80.58 +/- 2.70** | **80.89 +/- 2.62** | 0.0984 +/- 0.0048 | 0.1291 +/- 0.0124 | **0.8756 +/- 0.0319** |
| EEG only | 79.85 +/- 3.04 | 79.94 +/- 3.27 | 79.73 +/- 3.42 | **0.0966 +/- 0.0117** | **0.1264 +/- 0.0166** | 0.8729 +/- 0.0370 |
| EOG only | 67.17 +/- 4.67 | 64.70 +/- 5.68 | 66.33 +/- 4.89 | 0.1533 +/- 0.0195 | 0.2078 +/- 0.0253 | 0.6097 +/- 0.0946 |

## 各 Fold 详细结果

### EEG + EOG

运行目录前缀：`runs/seed_vig_baseline_best_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.798977 | 0.772379 | 0.797187 | 0.804859 | 0.851407 |
| Macro-F1 | 0.799683 | 0.781719 | 0.791489 | 0.797943 | 0.858342 |
| Balanced Acc | 0.820425 | 0.780001 | 0.783592 | 0.809075 | 0.851466 |
| MAE | 0.094644 | 0.095375 | 0.103579 | 0.104952 | 0.093506 |
| RMSE | 0.120663 | 0.123342 | 0.153155 | 0.128615 | 0.119565 |
| Pearson | 0.868453 | 0.906739 | 0.826273 | 0.862527 | 0.913788 |
| Test loss | 0.761363 | 0.703766 | 0.720353 | 0.600900 | 0.523007 |
| Best epoch | 4 | 1 | 4 | 2 | 2 |

### EEG Only

运行目录前缀：`runs/ablation_eeg_only_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.774425 | 0.767519 | 0.803069 | 0.793862 | 0.853708 |
| Macro-F1 | 0.776272 | 0.772293 | 0.798633 | 0.787529 | 0.862247 |
| Balanced Acc | 0.795450 | 0.757188 | 0.793344 | 0.780230 | 0.860105 |
| MAE | 0.099681 | 0.105813 | 0.110902 | 0.087437 | 0.079148 |
| RMSE | 0.123709 | 0.136199 | 0.151973 | 0.116284 | 0.103770 |
| Pearson | 0.858481 | 0.887247 | 0.820301 | 0.865744 | 0.932877 |
| Test loss | 0.768299 | 0.781709 | 0.765311 | 0.651821 | 0.488431 |
| Best epoch | 6 | 3 | 4 | 5 | 4 |

### EOG Only

运行目录前缀：`runs/ablation_eog_only_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.671867 | 0.673146 | 0.721995 | 0.705115 | 0.586445 |
| Macro-F1 | 0.619668 | 0.675912 | 0.702093 | 0.689054 | 0.548144 |
| Balanced Acc | 0.650262 | 0.678889 | 0.701774 | 0.710752 | 0.574977 |
| MAE | 0.156281 | 0.149904 | 0.147381 | 0.126200 | 0.186522 |
| RMSE | 0.203816 | 0.198400 | 0.204482 | 0.177841 | 0.254534 |
| Pearson | 0.548382 | 0.735668 | 0.633505 | 0.667245 | 0.463850 |
| Test loss | 0.926746 | 0.925618 | 0.915692 | 0.861145 | 1.216879 |
| Best epoch | 13 | 15 | 15 | 15 | 5 |

## 结果分析

EEG 是主要的疲劳判别模态。EEG-only 的结果已经非常接近 EEG+EOG，而 EOG-only 明显较弱。这说明当前模型的主要有效信息来自 EEG，而不是依赖 EOG 或眼动特征“取巧”获得高分。

EEG+EOG 在分类指标上整体最好，尤其是 Balanced Accuracy，相比 EEG-only 有小幅提升。这说明 EOG 能提供一定辅助信息，有助于提升三分类疲劳识别的鲁棒性。

不过，在连续 PERCLOS 回归指标上，EEG-only 的 MAE 和 RMSE 略优于 EEG+EOG。这说明当前融合方式更有利于离散疲劳分类，但对连续 PERCLOS 回归不一定最优。后续可以考虑设计模态自适应融合或任务特异性融合，使分类任务和回归任务分别使用更合适的模态信息。

总体结论：

```text
EEG-only 强；
EOG-only 明显弱；
EEG+EOG 分类效果最好；
EOG 更适合作为辅助增强模态，而不是主模态。
```

这支持当前论文主线：

> EEG 是驾驶疲劳识别的核心生理模态，EOG 提供辅助眼动/眼电信息，可以提升分类鲁棒性，但需要更精细的融合机制来进一步改善连续疲劳程度估计。

## 时间窗口长度消融结果

### 实验设置

- 模态：EEG + EOG
- 数据划分：within-experiment 5-fold session split
- 对比窗口长度：`T=1 / 4 / 8 / 16`
- 含义：
  - `T=1`：8 秒上下文
  - `T=4`：32 秒上下文
  - `T=8`：64 秒上下文
  - `T=16`：128 秒上下文

### 汇总结果

| 时间窗口 | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| T=1 | 78.35 +/- 5.09 | 79.46 +/- 3.59 | 80.23 +/- 2.93 | 0.0998 +/- 0.0136 | 0.1324 +/- 0.0171 | 0.8655 +/- 0.0436 |
| T=4 | 78.50 +/- 4.55 | 79.21 +/- 4.09 | 79.44 +/- 3.98 | 0.0986 +/- 0.0098 | 0.1301 +/- 0.0120 | 0.8705 +/- 0.0349 |
| T=8 | **80.50 +/- 2.57** | **80.58 +/- 2.70** | **80.89 +/- 2.62** | **0.0984 +/- 0.0048** | **0.1291 +/- 0.0124** | **0.8756 +/- 0.0319** |
| T=16 | 78.31 +/- 3.09 | 77.95 +/- 3.53 | 78.22 +/- 3.64 | 0.1002 +/- 0.0129 | 0.1355 +/- 0.0201 | 0.8540 +/- 0.0510 |

### 各 Fold 详细结果

#### T=1

运行目录前缀：`runs/ablation_t1_eeg_eog_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.694424 | 0.778924 | 0.813314 | 0.783591 | 0.847458 |
| Macro-F1 | 0.748335 | 0.786485 | 0.804422 | 0.777020 | 0.856543 |
| Balanced Acc | 0.797984 | 0.789974 | 0.786720 | 0.777546 | 0.859334 |
| MAE | 0.123930 | 0.095099 | 0.103263 | 0.093061 | 0.083517 |
| RMSE | 0.152682 | 0.123994 | 0.151992 | 0.123284 | 0.109812 |
| Pearson | 0.820089 | 0.908119 | 0.820793 | 0.854117 | 0.924588 |
| Test loss | 0.933029 | 0.673492 | 0.719594 | 0.646689 | 0.469315 |
| Best epoch | 2 | 2 | 3 | 1 | 2 |

#### T=4

运行目录前缀：`runs/ablation_t4_eeg_eog_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.715392 | 0.768116 | 0.804098 | 0.782609 | 0.854573 |
| Macro-F1 | 0.740472 | 0.776275 | 0.799113 | 0.780083 | 0.864498 |
| Balanced Acc | 0.747429 | 0.775305 | 0.791849 | 0.789824 | 0.867423 |
| MAE | 0.111764 | 0.101092 | 0.103037 | 0.094887 | 0.082338 |
| RMSE | 0.139602 | 0.130733 | 0.143856 | 0.126854 | 0.109475 |
| Pearson | 0.827788 | 0.894785 | 0.841491 | 0.864644 | 0.923572 |
| Test loss | 0.795524 | 0.714372 | 0.735938 | 0.667870 | 0.492830 |
| Best epoch | 2 | 1 | 5 | 2 | 5 |

#### T=8

运行目录前缀：`runs/seed_vig_baseline_best_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.798977 | 0.772379 | 0.797187 | 0.804859 | 0.851407 |
| Macro-F1 | 0.799683 | 0.781719 | 0.791489 | 0.797943 | 0.858342 |
| Balanced Acc | 0.820425 | 0.780001 | 0.783592 | 0.809075 | 0.851466 |
| MAE | 0.094644 | 0.095375 | 0.103579 | 0.104952 | 0.093506 |
| RMSE | 0.120663 | 0.123342 | 0.153155 | 0.128615 | 0.119565 |
| Pearson | 0.868453 | 0.906739 | 0.826273 | 0.862527 | 0.913788 |
| Test loss | 0.761363 | 0.703766 | 0.720353 | 0.600900 | 0.523007 |
| Best epoch | 4 | 1 | 4 | 2 | 2 |

#### T=16

运行目录前缀：`runs/ablation_t16_eeg_eog_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.763017 | 0.748792 | 0.774289 | 0.791465 | 0.838164 |
| Macro-F1 | 0.753939 | 0.756884 | 0.759047 | 0.779761 | 0.847783 |
| Balanced Acc | 0.791868 | 0.749293 | 0.749431 | 0.772803 | 0.847752 |
| MAE | 0.113904 | 0.102663 | 0.113659 | 0.088759 | 0.082208 |
| RMSE | 0.149451 | 0.134687 | 0.164684 | 0.120191 | 0.108425 |
| Pearson | 0.809314 | 0.894971 | 0.787337 | 0.854499 | 0.923776 |
| Test loss | 0.884788 | 0.840339 | 0.778265 | 0.671786 | 0.533750 |
| Best epoch | 4 | 1 | 1 | 3 | 4 |

### 时间窗口结果分析

`T=8` 在分类指标和回归相关性上整体最好，说明 64 秒上下文比单窗口或短上下文更适合当前 SEED-VIG 疲劳状态建模。`T=16` 并没有继续提升，反而在 Accuracy、Macro-F1、Balanced Accuracy 和 Pearson 上下降，说明过长上下文可能引入冗余或跨状态噪声。

该结果支持当前论文中的时间建模主张：

```text
疲劳不是孤立窗口事件；
连续上下文建模有价值；
但上下文长度需要适中，T=8 是当前设置下较优选择。
```

## 跨被试验证结果

### 实验设置

- 数据划分：`split_strategy=group_subject`
- 测试目标：同一 subject 不同时出现在训练集和测试集
- 运行范围：fold 0-4
- 对比模态：EEG-only 与 EEG+EOG
- 说明：此设置比 within-experiment session split 更严格，用于评估新被试泛化能力。

### 汇总结果

| 模态 | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| EEG + EOG | **55.39 +/- 9.90** | **53.07 +/- 10.60** | **54.50 +/- 8.56** | **0.1822 +/- 0.0584** | **0.2275 +/- 0.0646** | **0.6528 +/- 0.1957** |
| EEG only | 53.93 +/- 11.58 | 52.83 +/- 11.46 | 53.32 +/- 9.77 | 0.1835 +/- 0.0510 | 0.2281 +/- 0.0558 | 0.6037 +/- 0.1748 |

### EEG Only 跨被试各 Fold

运行目录前缀：`runs/group_subject_eeg_only_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.595059 | 0.524412 | 0.632647 | 0.624000 | 0.320471 |
| Macro-F1 | 0.607157 | 0.533829 | 0.651567 | 0.531087 | 0.317936 |
| Balanced Acc | 0.601018 | 0.543310 | 0.635833 | 0.532698 | 0.352911 |
| MAE | 0.197882 | 0.148298 | 0.150966 | 0.142836 | 0.277524 |
| RMSE | 0.252350 | 0.184367 | 0.184185 | 0.192382 | 0.327394 |
| Pearson | 0.558442 | 0.755031 | 0.798387 | 0.602496 | 0.303907 |
| Test loss | 1.615982 | 1.077472 | 0.955788 | 1.240340 | 2.641235 |
| Best epoch | 3 | 3 | 3 | 1 | 1 |

### EEG + EOG 跨被试各 Fold

运行目录前缀：`runs/group_subject_eeg_eog_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.507765 | 0.592353 | 0.688529 | 0.588471 | 0.392471 |
| Macro-F1 | 0.496601 | 0.584577 | 0.703498 | 0.476966 | 0.391651 |
| Balanced Acc | 0.520933 | 0.578665 | 0.691463 | 0.492294 | 0.441399 |
| MAE | 0.240724 | 0.121229 | 0.127928 | 0.158765 | 0.262333 |
| RMSE | 0.292850 | 0.158786 | 0.168047 | 0.202449 | 0.315270 |
| Pearson | 0.459446 | 0.886406 | 0.832478 | 0.689586 | 0.395963 |
| Test loss | 1.937370 | 1.028276 | 0.831059 | 1.230575 | 2.374221 |
| Best epoch | 2 | 1 | 1 | 1 | 1 |

### 跨被试结果分析

跨被试结果明显低于 within-experiment 结果，这是 SEED-VIG 驾驶疲劳识别中的关键难点。EEG+EOG 在跨被试设置下略优于 EEG-only：

```text
Accuracy:      53.93% -> 55.39%
Macro-F1:      52.83% -> 53.07%
Balanced Acc:  53.32% -> 54.50%
Pearson:       0.6037 -> 0.6528
```

这说明 EOG 对新被试泛化有一定辅助作用，但提升幅度有限。当前模型仍然存在明显的被试差异问题，尤其 fold 4 表现较弱。后续如果要提高论文说服力，应优先考虑跨被试鲁棒性方法，例如 subject-invariant representation、domain adversarial learning、subject normalization 或 temporal delta modeling。

## 任务头消融结果

### 实验设置

- 模态：EEG + EOG
- 时间窗口：`T=8`
- 数据划分：within-experiment 5-fold session split
- 对比任务头：
  - `classification`：三分类交叉熵
  - `classification_ordinal`：三分类 + 序数二分类
  - `classification_regression`：三分类 + PERCLOS 回归
  - `full`：三分类 + 序数二分类 + PERCLOS 回归

### 汇总结果

| 任务头配置 | Loss weights | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---|---:|---:|---:|---:|---:|---:|
| Classification only | 1.0,0.0,0.0 | 78.49 +/- 3.01 | 79.17 +/- 2.86 | 80.32 +/- 2.22 | 0.2213 +/- 0.0255 | 0.2585 +/- 0.0211 | 0.3803 +/- 0.1135 |
| Classification + Ordinal | 1.0,0.5,0.0 | 79.15 +/- 1.92 | 79.52 +/- 2.26 | 80.08 +/- 1.94 | 0.2651 +/- 0.0165 | 0.2966 +/- 0.0146 | 0.0371 +/- 0.2223 |
| Classification + Regression | 1.0,0.0,0.5 | 79.10 +/- 2.43 | 79.37 +/- 3.07 | 79.61 +/- 2.89 | **0.0975 +/- 0.0091** | 0.1299 +/- 0.0185 | 0.8742 +/- 0.0429 |
| Full | 1.0,0.5,0.5 | **80.50 +/- 2.57** | **80.58 +/- 2.70** | **80.89 +/- 2.62** | 0.0984 +/- 0.0048 | **0.1291 +/- 0.0124** | **0.8756 +/- 0.0319** |

### 各 Fold 详细结果

#### Classification Only

运行目录前缀：`runs/ablation_loss_classification_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.734527 | 0.784143 | 0.781074 | 0.796675 | 0.827877 |
| Macro-F1 | 0.751834 | 0.792212 | 0.781307 | 0.792679 | 0.840489 |
| Balanced Acc | 0.793403 | 0.799181 | 0.787762 | 0.788817 | 0.846760 |
| MAE | 0.242692 | 0.241282 | 0.219123 | 0.173272 | 0.229941 |
| RMSE | 0.267351 | 0.277506 | 0.261954 | 0.217574 | 0.268293 |
| Pearson | 0.558679 | 0.285745 | 0.249711 | 0.455937 | 0.351271 |
| Test loss | 0.665188 | 0.563535 | 0.556851 | 0.493420 | 0.404832 |
| Best epoch | 3 | 4 | 1 | 3 | 1 |

#### Classification + Ordinal

运行目录前缀：`runs/ablation_loss_classification_ordinal_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.777238 | 0.776471 | 0.784143 | 0.791049 | 0.828389 |
| Macro-F1 | 0.778801 | 0.784823 | 0.786489 | 0.785886 | 0.839969 |
| Balanced Acc | 0.803148 | 0.789311 | 0.794169 | 0.780550 | 0.836620 |
| MAE | 0.292297 | 0.275753 | 0.256687 | 0.250086 | 0.250577 |
| RMSE | 0.316689 | 0.309861 | 0.292999 | 0.285459 | 0.278008 |
| Pearson | 0.048969 | -0.336667 | 0.063705 | 0.046395 | 0.363301 |
| Test loss | 0.776546 | 0.701693 | 0.695132 | 0.628427 | 0.502923 |
| Best epoch | 3 | 1 | 1 | 3 | 3 |

#### Classification + Regression

运行目录前缀：`runs/ablation_loss_classification_regression_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.773402 | 0.802558 | 0.759335 | 0.789770 | 0.829923 |
| Macro-F1 | 0.775310 | 0.808502 | 0.752587 | 0.788890 | 0.843146 |
| Balanced Acc | 0.789234 | 0.805738 | 0.753825 | 0.788608 | 0.842846 |
| MAE | 0.102137 | 0.093750 | 0.111895 | 0.084800 | 0.094703 |
| RMSE | 0.125866 | 0.122603 | 0.165571 | 0.111816 | 0.123705 |
| Pearson | 0.862031 | 0.905590 | 0.800285 | 0.878052 | 0.925251 |
| Test loss | 0.632648 | 0.561864 | 0.622939 | 0.503094 | 0.423325 |
| Best epoch | 4 | 2 | 1 | 4 | 6 |

### 任务头结果分析

`classification only` 可以完成三分类任务，但连续 PERCLOS 估计明显较弱，说明单纯分类监督不足以学习稳定的疲劳程度表示。`classification_ordinal` 对分类有小幅帮助，但由于没有回归监督，PERCLOS 相关性接近失效，因此不能单独承担连续疲劳程度估计。

`classification_regression` 能恢复较强的 PERCLOS 预测能力，Pearson 与 full 配置非常接近，但分类指标仍低于 full。这说明回归头主要增强连续疲劳程度建模，而 ordinal head 对三分类边界和轻/重疲劳的有序关系仍有正则化价值。

综合结果，`full` 在 Accuracy、Macro-F1、Balanced Accuracy、RMSE 和 Pearson 上整体最优，是当前主模型最合理的统一多任务配置。论文中应表述为：PERCLOS 回归是主任务，分类头和序数头是由同一 PERCLOS 阈值派生的辅助监督与阈值化评估输出。分类头提供离散等级边界约束，序数头提供疲劳等级的有序约束，回归头直接学习连续警觉度；三者不是独立标签来源的“互补任务”，而是多粒度利用同源 PERCLOS 监督。

## 结构消融结果

### Temporal Transformer 消融

#### 实验设置

- 模态：EEG + EOG
- 时间窗口：`T=8`
- 数据划分：within-experiment 5-fold session split
- 任务头：`full`，即以 PERCLOS 回归为主，联合 PERCLOS 阈值化三分类与序数辅助头
- Full model：`temporal_layers=1`
- w/o Temporal Transformer：`temporal_layers=0`，保留连续窗口输入和位置编码，但不进行窗口间 self-attention 建模，直接使用最后一个窗口的融合表示做预测

#### 汇总结果

| 模型配置 | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| Full model | **80.50 +/- 2.57** | **80.58 +/- 2.70** | **80.89 +/- 2.62** | **0.0984 +/- 0.0048** | **0.1291 +/- 0.0124** | **0.8756 +/- 0.0319** |
| w/o Temporal Transformer | 78.45 +/- 4.94 | 78.81 +/- 4.25 | 79.96 +/- 3.40 | 0.1087 +/- 0.0103 | 0.1405 +/- 0.0156 | 0.8484 +/- 0.0420 |

#### w/o Temporal Transformer 各 Fold 详细结果

运行目录前缀：`runs/ablation_no_temporal_transformer_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.691304 | 0.801023 | 0.792327 | 0.798721 | 0.838875 |
| Macro-F1 | 0.718404 | 0.807003 | 0.780198 | 0.785804 | 0.849282 |
| Balanced Acc | 0.778355 | 0.809822 | 0.771970 | 0.775772 | 0.861908 |
| MAE | 0.120162 | 0.101387 | 0.121267 | 0.095336 | 0.105145 |
| RMSE | 0.153558 | 0.127074 | 0.163838 | 0.123956 | 0.134053 |
| Pearson | 0.826464 | 0.899175 | 0.782482 | 0.847476 | 0.886181 |
| Test loss | 0.903558 | 0.645527 | 0.704477 | 0.662844 | 0.532965 |
| Best epoch | 1 | 2 | 1 | 4 | 2 |

#### 结果分析

去掉 Temporal Transformer 后，分类和回归指标均下降：

```text
Accuracy: 80.50% -> 78.45%  (-2.05)
Macro-F1: 80.58% -> 78.81%  (-1.77)
Balanced Acc: 80.89% -> 79.96%  (-0.93)
Pearson: 0.8756 -> 0.8484  (-0.0272)
RMSE: 0.1291 -> 0.1405  (+0.0114)
```

这说明连续窗口不只是简单提供更多输入，窗口间 self-attention 对疲劳状态建模确实有贡献。该结果与时间窗口消融中的 `T=8` 最优结论相互支撑：疲劳识别需要适中的时间上下文，并且需要显式的时间依赖建模，而不是只把多个窗口堆在一起后取最后一个窗口。

### Channel-Frequency EEG Encoder 探索

#### 实验设置

- 模态：EEG + EOG
- 时间窗口：`T=8`
- 数据划分：within-experiment 5-fold session split
- 任务头：`full`，即三分类 + 序数分类 + PERCLOS 回归
- 对比对象：
  - 主模型默认 EEG encoder：`eeg_encoder=mlp`
  - 探索版 EEG encoder：`eeg_encoder=channel_frequency`

`channel_frequency` encoder 显式包含两个步骤：

```text
Frequency attention: 每个 EEG 通道内部，25 个频率 bin 做 self-attention
Channel attention: 每个时间窗口内，21 个 EEG 通道做 self-attention
```

#### 汇总结果

| EEG Encoder | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| MLP encoder | **80.50 +/- 2.57** | **80.58 +/- 2.70** | **80.89 +/- 2.62** | **0.0984 +/- 0.0048** | **0.1291 +/- 0.0124** | **0.8756 +/- 0.0319** |
| Channel-Frequency attention | 71.13 +/- 5.38 | 68.95 +/- 6.96 | 70.19 +/- 6.43 | 0.1378 +/- 0.0180 | 0.1854 +/- 0.0256 | 0.6903 +/- 0.1040 |

#### 各 Fold 详细结果

运行目录前缀：`runs/cf_encoder_eeg_eog_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.674425 | 0.672123 | 0.729923 | 0.670844 | 0.809207 |
| Macro-F1 | 0.625919 | 0.665453 | 0.701158 | 0.636524 | 0.818445 |
| Balanced Acc | 0.674000 | 0.673763 | 0.689550 | 0.645129 | 0.827187 |
| MAE | 0.156801 | 0.154794 | 0.142628 | 0.125117 | 0.109622 |
| RMSE | 0.212807 | 0.199902 | 0.200491 | 0.172521 | 0.141517 |
| Pearson | 0.552602 | 0.718134 | 0.646144 | 0.666047 | 0.868560 |
| Test loss | 0.942428 | 0.927713 | 0.893281 | 0.853998 | 0.633665 |
| Best epoch | 19 | 16 | 15 | 16 | 10 |

#### 结果分析

当前轻量纯 attention 版 Channel-Frequency encoder 明显弱于默认 MLP encoder，说明在 SEED-VIG 官方 DE 特征和当前数据规模下，直接对频率 bin 与通道 token 做 self-attention 训练不够稳定，可能存在过拟合或特征压缩不足的问题。

因此，当前主模型仍保留 `eeg_encoder=mlp`。如果后续继续改 EEG encoder，更推荐采用更保守的结构，例如：

```text
频率轴多尺度 Conv1D
+ channel attention / SE-like weighting
+ temporal transformer
```

## Baseline 对比实验

### 实验设置

- 数据集：SEED-VIG 官方特征数据
- 模态：EEG + EOG
- 时间窗口：`T=8`
- 数据划分：within-experiment 5-fold session split
- 对比模型：
  - `SVM`：flatten 后的 EEG+EOG 序列特征，Linear SVM
  - `Random Forest`：flatten 后的 EEG+EOG 序列特征
  - `MLP`：flatten 后的 EEG+EOG 序列特征，分类 + PERCLOS 回归
  - `GRU`：逐窗口 EEG+EOG 序列输入，分类 + PERCLOS 回归
  - `Ours`：默认主模型，`eeg_encoder=mlp` + EEG/EOG fusion + Temporal Transformer + full multitask heads

说明：SVM 和 Random Forest 只做三分类。其 MAE、RMSE、Pearson 是将预测类别粗略映射为 `0 / 0.5 / 1.0` 后与 PERCLOS 计算得到，仅作为参考；主模型、MLP、GRU 具有真实 PERCLOS 回归头。

### 汇总结果

| Model | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| SVM | 73.77 +/- 2.93 | 73.71 +/- 2.93 | 74.76 +/- 1.78 | 0.1812 +/- 0.0097 | 0.2358 +/- 0.0099 | 0.7631 +/- 0.0281 |
| Random Forest | 80.05 +/- 5.68 | **80.86 +/- 4.17** | 80.86 +/- 2.90 | 0.1453 +/- 0.0141 | 0.1887 +/- 0.0092 | 0.8365 +/- 0.0396 |
| MLP | 76.03 +/- 1.60 | 76.31 +/- 2.04 | 76.36 +/- 2.84 | 0.1107 +/- 0.0124 | 0.1544 +/- 0.0240 | 0.8144 +/- 0.0481 |
| GRU | 72.12 +/- 3.73 | 72.70 +/- 3.22 | 74.01 +/- 2.48 | 0.1124 +/- 0.0131 | 0.1555 +/- 0.0259 | 0.8088 +/- 0.0573 |
| Ours | **80.50 +/- 2.57** | 80.58 +/- 2.70 | **80.89 +/- 2.62** | **0.0984 +/- 0.0048** | **0.1291 +/- 0.0124** | **0.8756 +/- 0.0319** |

### 各 Fold 详细结果

#### SVM

运行目录前缀：`runs/baseline_svm_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.686189 | 0.733248 | 0.763939 | 0.737084 | 0.768286 |
| Macro-F1 | 0.689609 | 0.741390 | 0.761392 | 0.721657 | 0.771502 |
| Balanced Acc | 0.720272 | 0.739947 | 0.761708 | 0.744894 | 0.771365 |
| MAE | 0.190705 | 0.181559 | 0.163909 | 0.189864 | 0.179906 |
| RMSE | 0.228246 | 0.235452 | 0.221969 | 0.248694 | 0.244709 |
| Pearson | 0.731834 | 0.800633 | 0.785202 | 0.730762 | 0.766834 |

#### Random Forest

运行目录前缀：`runs/baseline_random_forest_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.688235 | 0.820460 | 0.831458 | 0.818926 | 0.843478 |
| Macro-F1 | 0.728401 | 0.826862 | 0.824160 | 0.814075 | 0.849340 |
| Balanced Acc | 0.757587 | 0.825036 | 0.800554 | 0.816396 | 0.843268 |
| MAE | 0.168818 | 0.149329 | 0.133351 | 0.146495 | 0.128682 |
| RMSE | 0.200576 | 0.195837 | 0.175964 | 0.190735 | 0.180506 |
| Pearson | 0.766108 | 0.876103 | 0.849041 | 0.823266 | 0.867783 |

#### MLP

运行目录前缀：`runs/baseline_mlp_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.759079 | 0.765985 | 0.745269 | 0.787468 | 0.743734 |
| Macro-F1 | 0.767579 | 0.775342 | 0.732256 | 0.790979 | 0.749530 |
| Balanced Acc | 0.787139 | 0.777986 | 0.724878 | 0.793770 | 0.734351 |
| MAE | 0.112472 | 0.107431 | 0.121992 | 0.088880 | 0.122933 |
| RMSE | 0.151252 | 0.143969 | 0.169347 | 0.117998 | 0.189376 |
| Pearson | 0.789245 | 0.872627 | 0.785015 | 0.870317 | 0.754883 |
| Test loss | 0.815658 | 0.614819 | 0.807721 | 0.523913 | 0.963236 |

#### GRU

运行目录前缀：`runs/baseline_gru_f`

| 指标 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.655243 | 0.735294 | 0.770077 | 0.722506 | 0.723018 |
| Macro-F1 | 0.674186 | 0.743924 | 0.771955 | 0.717952 | 0.726845 |
| Balanced Acc | 0.703862 | 0.740399 | 0.775617 | 0.755954 | 0.724574 |
| MAE | 0.121062 | 0.102977 | 0.108205 | 0.096725 | 0.133165 |
| RMSE | 0.157529 | 0.142722 | 0.144823 | 0.128659 | 0.203871 |
| Pearson | 0.782880 | 0.870364 | 0.839719 | 0.841679 | 0.709273 |
| Test loss | 0.851351 | 0.690559 | 0.570543 | 0.704348 | 0.939794 |

### Baseline 结果分析

Random Forest 在三分类指标上非常接近主模型，甚至 Macro-F1 略高，但其连续 PERCLOS 估计明显弱于主模型。主模型在 MAE、RMSE 和 Pearson 上均为最优，说明多任务回归头和时间建模对连续疲劳程度估计有明显价值。

相比 MLP 和 GRU，主模型在分类与回归指标上均更强，说明当前改进不是简单 flatten MLP 或普通循环时序模型能够替代的。综合来看，主模型的优势主要体现在：

```text
分类性能与强传统模型 Random Forest 相当或略优；
连续 PERCLOS 回归明显优于所有 baseline；
Temporal Transformer + 多任务头使模型同时具备离散疲劳等级识别和连续疲劳程度估计能力。
```

## 复现命令

汇总已完成的 5-fold 结果：

```bash
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix seed_vig_baseline_best_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_eeg_only_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_eog_only_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_t1_eeg_eog_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_t4_eeg_eog_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_t16_eeg_eog_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix group_subject_eeg_only_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix group_subject_eeg_eog_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_loss_classification_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_loss_classification_ordinal_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_loss_classification_regression_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix ablation_no_temporal_transformer_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix cf_encoder_eeg_eog_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix baseline_svm_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix baseline_random_forest_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix baseline_mlp_f --folds 0 1 2 3 4
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix baseline_gru_f --folds 0 1 2 3 4
```

w/o Temporal Transformer 训练命令示例：

```bash
conda run -n torch python experiments/train_placeholder.py --data-mode seed_vig --data-root ..\data\SEED-VIG --epochs 20 --sequence-length 8 --batch-size 16 --embedding-dim 64 --attention-heads 4 --temporal-layers 0 --split train --eval-split test --split-strategy within_experiment_5fold --fold 0 --run-dir runs\ablation_no_temporal_transformer_f0 --tensorboard --early-stopping-patience 5 --early-stopping-min-delta 0.0001 --device cuda --modalities "eeg,eog" --loss-mode full
```

## Fair Eval 与 Binary 任务修正

当前 `fair-eval-binary-validation` 分支已实现：

```text
train fold: 用于参数更新
validation fold: 用于 early stopping / best checkpoint
test fold: 只在训练结束后评估一次
```

分类标签现在支持两种模式：

```text
three_class:
PERCLOS <= 0.35        -> class 0
0.35 < PERCLOS <= 0.70 -> class 1
PERCLOS > 0.70         -> class 2

binary:
PERCLOS <= 0.35 -> class 0
PERCLOS > 0.35  -> class 1
```

下一轮正式实验建议重新跑：

```bash
# 三分类：Ours
conda run -n torch python experiments/train_placeholder.py --data-mode seed_vig --data-root ..\data\SEED-VIG --epochs 20 --sequence-length 8 --batch-size 16 --embedding-dim 64 --attention-heads 4 --split train --validation-split val --eval-split test --fold 0 --run-dir runs\fair_eval_ours_three_class_f0 --tensorboard --early-stopping-patience 5 --early-stopping-min-delta 0.0001 --device cuda --label-mode three_class

# 三分类：Random Forest
conda run -n torch python experiments/train_baselines.py --model random_forest --data-mode seed_vig --data-root ..\data\SEED-VIG --sequence-length 8 --batch-size 16 --split train --eval-split test --fold 0 --run-dir runs\fair_eval_rf_three_class_f0 --label-mode three_class

# 二分类：Ours
conda run -n torch python experiments/train_placeholder.py --data-mode seed_vig --data-root ..\data\SEED-VIG --epochs 20 --sequence-length 8 --batch-size 16 --embedding-dim 64 --attention-heads 4 --split train --validation-split val --eval-split test --fold 0 --run-dir runs\fair_eval_ours_binary_f0 --tensorboard --early-stopping-patience 5 --early-stopping-min-delta 0.0001 --device cuda --label-mode binary

# 二分类：Random Forest
conda run -n torch python experiments/train_baselines.py --model random_forest --data-mode seed_vig --data-root ..\data\SEED-VIG --sequence-length 8 --batch-size 16 --split train --eval-split test --fold 0 --run-dir runs\fair_eval_rf_binary_f0 --label-mode binary
```

原版 HMS-TENet 复现仓库 `D:\eeg-eog\HMS-TENet-repro-original` 也已加入相同的 fair eval 和 binary 标签模式。二分类复现命令：

```bash
conda run -n torch python experiments\train_original_hmstenet.py --data-root ..\data\SEED-VIG --epochs 20 --batch-size 16 --fold 0 --run-dir runs\fair_eval_hmstenet_binary_f0 --tensorboard --early-stopping-patience 5 --early-stopping-min-delta 0.0001 --device cuda --label-mode binary
```

### Fair Eval 已完成结果

说明：以下结果均使用严格流程，`val_loss` 选择 best checkpoint，`test` 只在最后评估一次。旧的 `80.50 +/- 2.57%` 三分类结果属于探索阶段结果，不能直接作为正式论文主表。

#### 三分类结果

| Model | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | Kappa | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | **77.49 +/- 8.77** | **78.20 +/- 7.57** | **77.91 +/- 6.91** | **0.6333 +/- 0.1496** | 0.1561 +/- 0.0251 | 0.2030 +/- 0.0205 | 0.7963 +/- 0.0931 |
| Ours | 72.96 +/- 4.75 | 73.11 +/- 3.83 | 73.32 +/- 2.82 | 0.5607 +/- 0.0820 | **0.1173 +/- 0.0123** | **0.1524 +/- 0.0168** | **0.8260 +/- 0.0578** |

三分类结论：严格 train/val/test 后，Ours 的分类精度低于 Random Forest，但连续 PERCLOS 回归明显更好。这说明当前模型优势主要在“连续疲劳程度估计”，不是纯离散分类；如果论文主打三分类准确率，现阶段说服力不足。

#### 三分类主模型收束更新

以下结果均使用严格 `train -> val -> test` 流程，`val_loss` 选择 best checkpoint，`test` 只在最后评估一次。

| 配置 | 运行目录前缀 | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---|---:|---:|---:|---:|---:|---:|
| weighted-sum + 1-layer Transformer | `runs/paper_full_model_f` | 72.44 +/- 4.59 | 73.10 +/- 3.42 | 72.96 +/- 2.46 | 0.1109 +/- 0.0104 | 0.1457 +/- 0.0143 | 0.8339 +/- 0.0575 |
| concat + 1-layer Transformer | `runs/paper_concat_fusion_f` | **76.95 +/- 4.30** | **77.64 +/- 3.79** | **78.32 +/- 3.52** | 0.1030 +/- 0.0152 | **0.1382 +/- 0.0213** | **0.8497 +/- 0.0577** |
| concat + 2-layer Transformer | `runs/paper_concat_temporal_l2_f` | 74.40 +/- 5.94 | 75.49 +/- 5.39 | 76.38 +/- 4.82 | 0.1095 +/- 0.0146 | 0.1446 +/- 0.0196 | 0.8378 +/- 0.0476 |
| concat + 4-layer Transformer | `runs/paper_concat_temporal_l4_f` | 76.48 +/- 4.99 | 77.05 +/- 4.78 | 78.17 +/- 4.17 | 0.1062 +/- 0.0143 | 0.1401 +/- 0.0183 | 0.8449 +/- 0.0473 |
| weighted-sum + delta_gate | `runs/paper_delta_gate_f` | 75.72 +/- 4.74 | 76.10 +/- 4.61 | 76.40 +/- 4.17 | **0.1022 +/- 0.0131** | 0.1393 +/- 0.0166 | 0.8491 +/- 0.0461 |
| concat + delta_gate | `runs/paper_concat_delta_gate_f` | 74.24 +/- 7.53 | 74.63 +/- 7.03 | 75.30 +/- 6.35 | 0.1117 +/- 0.0186 | 0.1517 +/- 0.0264 | 0.8090 +/- 0.0839 |

主模型收束为 `concat + 1-layer Transformer`。原因是：

```text
1. concat 融合明显优于原 weighted-sum 融合；
2. Transformer 层数从 1 增加到 2/4 没有带来稳定收益；
3. delta_gate 单独表现接近，但与 concat 叠加后下降；
4. 因此当前最稳配置是 concat fusion + shallow temporal Transformer。
```

#### 纯回归主模型结果

SEED-VIG 官方标签是连续 PERCLOS，因此又补跑了 `concat + 1-layer Transformer + loss_mode=regression`。该配置训练时只优化 PERCLOS 回归损失；三分类指标由预测 PERCLOS 按同一阈值规则离散化后计算，不使用分类头输出。

运行目录前缀：`runs/paper_concat_regression_clean_f`

| 配置 | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| concat + 1-layer Transformer + regression-only | 74.80 +/- 6.68 | 75.91 +/- 5.94 | 76.46 +/- 5.36 | **0.0996 +/- 0.0149** | **0.1346 +/- 0.0174** | **0.8639 +/- 0.0468** |

各 fold 结果：

```text
Accuracy: 0.646036, 0.757289, 0.792327, 0.706394, 0.838107
Macro-F1: 0.677878, 0.762538, 0.788430, 0.716308, 0.850592
RMSE:     0.156520, 0.141310, 0.139902, 0.131252, 0.103809
Pearson:  0.796416, 0.880820, 0.860062, 0.843091, 0.939029
```

与 full multitask 的 `concat + 1-layer Transformer` 相比：

```text
Accuracy: 76.95% -> 74.80%  (-2.15)
Macro-F1: 77.64% -> 75.91%  (-1.73)
RMSE:     0.1382 -> 0.1346  (better)
Pearson:  0.8497 -> 0.8639  (better)
```

因此，如果论文定位为连续 PERCLOS/警觉度估计，纯回归版本更适合作为最终主模型。分类指标略低可以接受，因为它们只是预测 PERCLOS 的阈值化评估，不是训练目标。

#### 二分类结果

| Model | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | Kappa | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | **81.81 +/- 8.93** | **79.11 +/- 7.77** | 79.14 +/- 5.99 | **0.5934 +/- 0.1365** | 0.3849 +/- 0.0453 | 0.4533 +/- 0.0466 | 0.5503 +/- 0.0680 |
| Ours | 80.78 +/- 6.38 | 78.28 +/- 5.58 | **79.15 +/- 5.15** | 0.5719 +/- 0.1022 | **0.1417 +/- 0.0235** | **0.1828 +/- 0.0307** | **0.7446 +/- 0.0932** |
| Repaired HMS-TENet | 76.69 +/- 2.92 | 73.49 +/- 2.24 | 74.58 +/- 3.37 | 0.4761 +/- 0.0425 | 0.3930 +/- 0.0318 | 0.4638 +/- 0.0256 | 0.4451 +/- 0.0489 |

二分类结论：Ours 明显优于 repaired HMS-TENet，说明当前基于 SEED-VIG EEG+EOG 的改造是有效的；但 Random Forest 的二分类准确率略高于 Ours。Ours 的核心优势仍然是同时保持较好的分类结果和明显更强的连续 PERCLOS 估计能力。

## Binary Group-Subject Fair Eval

### 实验设置

这一组用于回答：在严格跨被试二分类设置下，`Ours / Random Forest / repaired HMS-TENet` 谁更强。

```text
任务：binary classification + PERCLOS regression
标签：PERCLOS <= 0.35 为 class 0，PERCLOS > 0.35 为 class 1
划分：group_subject
选择模型：val_loss
测试：test subject fold 只在最后评估一次
```

运行目录：

```text
Ours:              runs/fair_eval_group_subject_ours_binary_f*
Random Forest:     runs/fair_eval_group_subject_rf_binary_f*
Repaired HMS-TENet: D:\eeg-eog\HMS-TENet-repro-original\runs\fair_eval_group_subject_hmstenet_binary_f*
```

### 汇总结果

| Model | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | Kappa | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repaired HMS-TENet | **74.06 +/- 8.78** | **70.55 +/- 10.61** | **70.57 +/- 11.26** | **0.4135 +/- 0.2125** | 0.4145 +/- 0.0371 | 0.4866 +/- 0.0326 | 0.3661 +/- 0.1084 |
| Ours | 63.33 +/- 9.03 | 59.50 +/- 7.26 | 61.56 +/- 5.67 | 0.2306 +/- 0.1349 | **0.2077 +/- 0.0428** | **0.2567 +/- 0.0483** | **0.5357 +/- 0.1873** |
| Random Forest | 65.48 +/- 10.65 | 52.97 +/- 14.04 | 56.34 +/- 11.05 | 0.1423 +/- 0.2415 | 0.4808 +/- 0.0682 | 0.5485 +/- 0.0572 | 0.2294 +/- 0.1492 |

### 结果分析

严格跨被试二分类下，repaired HMS-TENet 的分类指标明显最好，说明 HMS-TENet 的拓扑注意力和 split-band fusion 对跨被试二分类仍有价值。Ours 在分类上落后，但 PERCLOS 连续估计明显最好：

```text
Pearson:
Ours              0.5357
Repaired HMS-TENet 0.3661
Random Forest     0.2294
```

Random Forest 的 Accuracy 不低，但 Macro-F1 和 class 0 recall 明显较弱，说明它更偏向预测多数类，不适合作为疲劳程度估计模型。

这一组结果进一步说明：当前 Ours 不适合只按二分类 Accuracy 作为唯一主指标。更合理的论文定位是：

```text
HMS-TENet 类结构更擅长跨被试二分类；
Ours 更擅长连续 PERCLOS 疲劳程度估计；
SEED-VIG 原始标签是连续 PERCLOS，因此回归指标应作为核心评价之一。
```

## Three-Class Group-Subject Concat Ablation

### 实验设置

这一组使用最终主模型配置 `concat + 1-layer Transformer`，在严格 `group_subject` 三分类设置下比较 EEG-only、EOG-only 和 EEG+EOG。

```text
任务：primary PERCLOS regression + threshold-based three-class/ordinal auxiliary outputs
划分：group_subject
选择模型：val_loss
融合：concat
时间模块：1-layer Temporal Transformer
测试：test subject fold 只在最后评估一次
```

### 汇总结果

| 模态 | 运行目录前缀 | Accuracy (%) | Macro-F1 (%) | Balanced Acc (%) | MAE | RMSE | Pearson |
|---|---|---:|---:|---:|---:|---:|---:|
| EEG + EOG | `runs/paper_concat_group_subject_f` | 49.12 +/- 9.64 | 46.59 +/- 10.06 | 50.70 +/- 9.46 | 0.2014 +/- 0.0554 | 0.2563 +/- 0.0611 | **0.5746 +/- 0.1978** |
| EEG only | `runs/paper_concat_group_subject_eeg_f` | 49.63 +/- 10.71 | 46.29 +/- 11.48 | 50.79 +/- 9.30 | 0.2059 +/- 0.0502 | 0.2737 +/- 0.0456 | 0.5339 +/- 0.1642 |
| EOG only | `runs/paper_concat_group_subject_eog_f` | **52.81 +/- 7.10** | **49.55 +/- 6.26** | **53.51 +/- 4.40** | **0.1946 +/- 0.0431** | **0.2532 +/- 0.0491** | 0.4938 +/- 0.1662 |

### 结果分析

跨被试阈值化三分类评估下，EOG-only 的分类指标略高于 EEG+EOG，但 EEG+EOG 的 Pearson 最高。这说明 EOG 对跨被试离散疲劳类别边界有帮助，而 EEG+EOG 融合更利于连续 PERCLOS 趋势估计。该结果也进一步说明论文不应只围绕 classification accuracy 展开，而应把连续 PERCLOS/警觉度估计作为核心叙事，分类结果作为阈值化评估与辅助输出。

## 论文实验章节收束建议

正式论文实验章节建议按以下顺序组织：

```text
1. Experimental protocol
   - SEED-VIG EEG/EOG/PERCLOS
   - primary task: continuous PERCLOS/vigilance estimation
   - three-class and ordinal labels derived from PERCLOS thresholds
   - train/val/test split, val_loss model selection, final test evaluation

2. Overall comparison
   - Random Forest / repaired HMS-TENet / proposed framework
   - 强调 proposed framework 的优势是连续 PERCLOS/警觉度估计，分类是阈值化评估，不是纯分类榨分

3. Modality analysis
   - EEG-only / EOG-only / EEG+EOG
   - 回答 EOG 是否只是重建 PERCLOS，以及 EEG 是否仍有贡献

4. Fusion and temporal ablations
   - weighted-sum vs concat
   - temporal_layers = 1 / 2 / 4
   - Transformer vs delta_gate

5. Cross-subject generalization
   - group_subject 下性能明显下降
   - 说明 subject shift 是主要挑战
   - repaired HMS-TENet 分类更强，但 proposed framework 的连续估计更有优势

6. Discussion
   - PERCLOS 与 EOG 天然相关
   - 分类标签与回归标签同源
   - 短序列下 1-layer Transformer 足够，深层不稳定
   - 跨被试泛化仍需 subject-invariant 方法
```

## Paper-Style Intra-Subject 复现实验

### 目的

HMS-TENet 原文 Table 3 报告了非常高的 intra-subject 结果：

```text
Classification Accuracy mean = 97.96%
Regression COR mean           = 0.9883
Regression RMSE mean          = 0.0396
```

为了判断该高分主要来自模型本身还是实验协议差异，我们在 `HMS-TENet-repro-original` 中增加了 paper-style 宽松复现实验。

### 设置

- 代码分支：`repro/paper-style-intra-subject`
- 脚本：`experiments/train_paper_style_intra_subject.py`
- 数据：SEED-VIG 官方特征
- 单位：23 个实验文件逐一训练/测试
- 唯一 subject 数：21 个，其中 subject 4 和 5 各有两个实验文件
- 分类任务：binary，`PERCLOS <= 0.35` 为 class 0，`PERCLOS > 0.35` 为 class 1
- 划分方式：同一实验文件内随机窗口划分

```text
train: 70%
val:   10%
test:  20%
```

该设置是为了接近原文 Table 3 的 intra-subject 风格，属于宽松复现实验，不作为正式论文主表。

### 结果

运行目录：

```text
D:\eeg-eog\HMS-TENet-repro-original\runs\paper_style_intra_experiment_binary
```

| Setting | Rows | Accuracy (%) | Macro-F1 (%) | COR | RMSE |
|---|---:|---:|---:|---:|---:|
| Paper-style intra-experiment | 23 | 88.64 +/- 6.63 | 77.72 +/- 14.14 | 0.8803 +/- 0.1675 | 0.0850 +/- 0.0480 |
| HMS-TENet paper Table 3 | 23 subjects | 97.96 +/- 2.13 | 98.30 +/- 1.67 | 0.9883 +/- 0.0080 | 0.0396 +/- 0.0141 |

### 解释

Paper-style 随机窗口划分确实会显著提高结果，但当前复现仍低于原文 Table 3。主要可能原因：

```text
1. 原文分类阈值没有明确公开，当前按常见 0.35 二分类实现；
2. 原文使用 alpha/beta/gamma 三个频带 DE 特征，而当前从 2Hz 25-bin 特征近似重采样；
3. 原文 split-band fusion 的输入构造与公开代码/当前适配仍可能不完全一致；
4. 原文可能使用了更宽松或不同的 intra-subject 划分；
5. 本地数据是 23 个实验文件，但唯一 subject id 为 21 个，subject 4 和 5 各有两个 session。
```

因此，原文 97% 不应直接和当前 strict fair eval 结果比较。更合理的论文写法是：

```text
宽松 intra-subject 协议下，repaired HMS-TENet 可达到约 88.64%；
严格 train/val/test fair eval 下，Ours 二分类达到 80.78%，明显优于 repaired HMS-TENet 的 76.69%；
Ours 的主要优势体现在连续 PERCLOS 估计，而不是单纯追求最高分类准确率。
```

## Paper-Style 对齐实验：5Bands 与阈值

### 目的

继续解释为什么当前 repaired HMS-TENet 复现结果低于原文 97.96%。原文方法描述中使用 alpha、beta、gamma 三个 EEG 频带，而上一轮 paper-style 复现使用的是 `EEG_Feature_2Hz` 中 25 个频率 bin 的近似重采样。因此本轮改为使用官方 `EEG_Feature_5Bands`，并只取：

```text
alpha: 8-14 Hz
beta:  14-31 Hz
gamma: 31-50 Hz
```

同时测试不同 PERCLOS 二分类阈值。

### 设置

- 代码分支：`HMS-TENet-repro-original/repro/paper-style-alignment`
- 脚本：`experiments/train_paper_style_intra_subject.py`
- 参数新增：

```text
--eeg-source 2hz|5bands
--binary-threshold 0.30/0.35/0.40
```

- 协议：paper-style intra-experiment random window split
- 单位：23 个实验文件
- 划分：train 70%，val 10%，test 20%
- 模型：repaired HMS-TENet，分类和回归分开训练

### 汇总结果

| EEG Source | Threshold | Accuracy (%) | Macro-F1 (%) | COR | RMSE |
|---|---:|---:|---:|---:|---:|
| 2Hz approximate | 0.35 | 88.64 +/- 6.63 | 77.72 +/- 14.14 | 0.8803 +/- 0.1675 | 0.0850 +/- 0.0480 |
| 5Bands alpha/beta/gamma | 0.30 | **91.18 +/- 6.70** | 75.49 +/- 15.27 | 0.9044 +/- 0.0837 | 0.0801 +/- 0.0355 |
| 5Bands alpha/beta/gamma | 0.35 | 89.87 +/- 7.03 | 80.48 +/- 13.16 | **0.9249 +/- 0.0554** | **0.0718 +/- 0.0210** |
| 5Bands alpha/beta/gamma | 0.40 | 85.86 +/- 10.79 | **80.81 +/- 13.31** | 0.9153 +/- 0.0635 | 0.0776 +/- 0.0340 |

### 结论

使用官方 `EEG_Feature_5Bands` 后，结果相比 2Hz 近似有所提升，尤其是回归指标：

```text
COR:  0.8803 -> 0.9249
RMSE: 0.0850 -> 0.0718
```

但仍未达到原文：

```text
Accuracy 97.96%
COR      0.9883
RMSE     0.0396
```

阈值实验显示，`0.30` 可以提高 Accuracy 到 91.18%，但 Macro-F1 下降，说明高准确率部分来自类别不均衡；`0.35` 的分类和回归更均衡；`0.40` 没有带来准确率提升。因此，当前差距不能仅靠 PERCLOS 阈值解释，更可能来自：

```text
1. 原文从 Raw_Data 重新提取 8 秒内时序 DE，而当前 5Bands 官方特征没有 16 个时间片；
2. 当前 5Bands 适配只能把 alpha/beta/gamma 标量重复到 16 维，仍不是原文真正的 [3,17,16] 时序特征；
3. 原文具体 intra-subject 划分细节仍不透明；
4. 原文分类标签阈值仍未明确公开。
```

下一步若继续追原文 97%，最应该尝试的是从 `Raw_Data` 复现原仓库 `dataprocessing/bands.py` 的 8 秒内三频带 DE 提取，而不是继续调分类阈值。
