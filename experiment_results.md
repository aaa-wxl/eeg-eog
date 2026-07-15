# SEED-VIG 实验结果记录

更新时间：2026-07-15

## 最终任务定位

本文主任务是连续 PERCLOS/驾驶警觉度估计。SEED-VIG 提供的是连续 PERCLOS 标签，三分类标签由 PERCLOS 阈值派生，并不是数据集原生独立分类标签。

因此正式论文采用：

- 训练目标：`loss_mode=regression`
- 损失函数：Smooth L1 PERCLOS 回归损失
- 分类指标：由预测 PERCLOS 按阈值离散化后计算
- 输入：SEED-VIG 官方预处理后的 EEG 频域特征和 EOG 特征，不是原始 EEG 波形
- 主模型：concat 融合 + 1-layer Temporal Transformer
- 核心指标：MAE、RMSE、Pearson

## 统一实验设置

- 数据集：SEED-VIG 官方特征数据
- 输入长度：`T=8`
- 嵌入维度：`embedding_dim=64`
- attention heads：4
- epoch 上限：20
- early stopping：基于 `val_loss`
- test set：只在训练完成后最终评估
- folds：0-4，表中为 mean +/- std

## 旧版主结果：within-experiment 5-fold

| 方法 | 运行前缀 | Accuracy (%) | Macro-F1 (%) | MAE | RMSE | Pearson |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | `runs/paper_random_forest_f` | **77.49 +/- 8.77** | **78.20 +/- 7.57** | 0.1561 +/- 0.0251 | 0.2030 +/- 0.0205 | 0.7963 +/- 0.0931 |
| Repaired HMS-TENet | `runs/paper_repaired_hmstenet_f` | 66.37 +/- 3.04 | 65.08 +/- 3.47 | 0.2292 +/- 0.0207 | 0.3097 +/- 0.0184 | 0.5706 +/- 0.0535 |
| Ours: concat + 1-layer Transformer + regression | `runs/paper_concat_regression_clean_f` | 74.80 +/- 6.68 | 75.91 +/- 5.94 | **0.0996 +/- 0.0149** | **0.1346 +/- 0.0174** | **0.8639 +/- 0.0468** |

说明：这里的 Random Forest 是早期分类基线，连续值由类别近似映射得到，不应作为最终纯回归主表的核心对比。

## 纯回归对比实验：within-experiment 5-fold

| 方法 | 运行前缀 | Accuracy (%) | Macro-F1 (%) | MAE | RMSE | Pearson |
|---|---|---:|---:|---:|---:|---:|
| Ridge regression | `runs/paper_regression_baseline_ridge_f` | 76.53 +/- 4.06 | 76.50 +/- 5.11 | 0.1056 +/- 0.0069 | 0.1360 +/- 0.0093 | 0.8575 +/- 0.0393 |
| Random Forest regression | `runs/paper_regression_baseline_random_forest_f` | **76.98 +/- 9.72** | **77.66 +/- 8.41** | **0.0925 +/- 0.0201** | **0.1226 +/- 0.0214** | **0.8866 +/- 0.0561** |
| MLP regression | `runs/paper_regression_baseline_mlp_f` | 69.59 +/- 3.54 | 69.54 +/- 4.65 | 0.1218 +/- 0.0152 | 0.1727 +/- 0.0208 | 0.7933 +/- 0.0507 |
| GRU regression | `runs/paper_regression_baseline_gru_f` | 74.04 +/- 1.75 | 74.12 +/- 2.16 | 0.1076 +/- 0.0078 | 0.1563 +/- 0.0113 | 0.8059 +/- 0.0442 |
| Delta-TCN regression | `runs/paper_regression_baseline_delta_tcn_f` | 74.03 +/- 5.82 | 74.83 +/- 5.03 | 0.1066 +/- 0.0147 | 0.1500 +/- 0.0143 | 0.8207 +/- 0.0581 |
| Ours: concat + 1-layer Transformer + regression | `runs/paper_concat_regression_clean_f` | 74.80 +/- 6.68 | 75.91 +/- 5.94 | 0.0996 +/- 0.0149 | 0.1346 +/- 0.0174 | 0.8639 +/- 0.0468 |

结论：Random Forest regression 是 within-experiment 下最强的传统基线，主模型不能写成“全面优于传统方法”。更稳的论文表述是：本文模型优于 MLP/GRU/Delta-TCN 等深度时序基线，并接近 Ridge regression；但浅层树模型在同被试/同实验分布下仍有优势，说明 SEED-VIG 官方特征中存在较强的非深度可利用结构。

## 纯回归主线消融

| 配置 | 参数量 | Accuracy (%) | Macro-F1 (%) | MAE | RMSE | Pearson |
|---|---:|---:|---:|---:|---:|---:|
| weighted-sum + 1-layer Transformer | 96,490 | 75.26 +/- 5.38 | 76.07 +/- 4.57 | **0.0978 +/- 0.0109** | 0.1356 +/- 0.0140 | 0.8577 +/- 0.0428 |
| concat + no temporal encoder | 54,762 | 73.24 +/- 7.91 | 74.22 +/- 7.05 | 0.1018 +/- 0.0197 | 0.1377 +/- 0.0237 | 0.8510 +/- 0.0603 |
| concat + 1-layer Transformer | 104,746 | 74.80 +/- 6.68 | 75.91 +/- 5.94 | 0.0996 +/- 0.0149 | 0.1346 +/- 0.0174 | **0.8639 +/- 0.0468** |
| concat + 2-layer Transformer | 154,730 | **76.78 +/- 6.34** | **77.33 +/- 5.87** | 0.0966 +/- 0.0181 | **0.1344 +/- 0.0250** | 0.8572 +/- 0.0519 |
| concat + 4-layer Transformer | 254,698 | 76.20 +/- 7.03 | 77.03 +/- 6.10 | 0.0973 +/- 0.0188 | 0.1354 +/- 0.0254 | 0.8571 +/- 0.0566 |
| EEG-only + 1-layer Transformer | - | 76.90 +/- 6.43 | 77.44 +/- 5.86 | 0.0995 +/- 0.0176 | 0.1386 +/- 0.0252 | 0.8462 +/- 0.0720 |
| EOG-only + 1-layer Transformer | - | 56.18 +/- 9.66 | 50.74 +/- 11.05 | 0.1723 +/- 0.0254 | 0.2266 +/- 0.0314 | 0.5204 +/- 0.1477 |

结论：

- EEG-only 已经较强，说明模型并不是单纯依赖 EOG 近似重建 PERCLOS。
- EOG-only 明显较弱，反驳了“只靠眼电即可完成任务”的解释。
- EEG+EOG 融合相对 EEG-only 在 RMSE 和 Pearson 上更好，说明 EOG 更适合作为辅助模态。
- weighted-sum 的 MAE 略好，但 concat 的 Pearson 最好，且更能保留模态独立表示；论文中应写成“表现相近，本文采用 concat 作为主模型”，不要写成 concat 显著优于 weighted-sum。
- 2 层和 4 层没有带来稳定收益。考虑到 `T=8` 时一层 self-attention 已可覆盖全部窗口，1 层是更稳、更轻的主模型。

## 纯回归窗口长度消融

| 窗口长度 | 运行前缀 | Accuracy (%) | Macro-F1 (%) | MAE | RMSE | Pearson |
|---|---|---:|---:|---:|---:|---:|
| T=1 | `runs/paper_regression_t1_f` | 73.44 +/- 5.37 | 74.91 +/- 4.01 | 0.1027 +/- 0.0122 | 0.1394 +/- 0.0153 | 0.8539 +/- 0.0482 |
| T=4 | `runs/paper_regression_t4_f` | 75.44 +/- 5.98 | 76.12 +/- 5.41 | **0.0983 +/- 0.0152** | 0.1358 +/- 0.0211 | 0.8559 +/- 0.0565 |
| T=8 | `runs/paper_concat_regression_clean_f` | 74.80 +/- 6.68 | 75.91 +/- 5.94 | 0.0996 +/- 0.0149 | **0.1346 +/- 0.0174** | **0.8639 +/- 0.0468** |
| T=16 | `runs/paper_regression_t16_f` | 74.49 +/- 7.58 | 75.42 +/- 6.43 | 0.0994 +/- 0.0170 | 0.1388 +/- 0.0213 | 0.8446 +/- 0.0581 |

结论：窗口长度不是越长越好。`T=8` 的 Pearson 最高、RMSE 也最优，说明适中短时序上下文更稳；`T=1` 和 `T=4` 也能工作，说明时序上下文收益存在但不应被夸大；`T=16` 没有继续提升，可能引入跨状态冗余。

## 跨被试纯回归主模型

| 设置 | 运行前缀 | Accuracy (%) | Macro-F1 (%) | MAE | RMSE | Pearson |
|---|---|---:|---:|---:|---:|---:|
| group-subject, concat + 1-layer Transformer + regression | `runs/paper_regression_group_subject_f` | 52.81 +/- 13.03 | 50.31 +/- 14.59 | 0.1933 +/- 0.0429 | 0.2564 +/- 0.0428 | 0.5849 +/- 0.1591 |

结论：跨被试泛化明显低于 within-experiment，是当前工作的主要局限。论文中可以报告该结果，但不要把跨被试分类作为卖点。

## 正式论文建议

正式论文主线应写成：

> 本文系统研究 EEG-EOG 融合与短时序 Transformer 在 SEED-VIG 连续 PERCLOS 驾驶警觉度估计中的作用。

不要写成：

> 本文提出一个全新的 Transformer 分类网络。

主要贡献建议保留三点：

1. 连续 PERCLOS 回归定位，分类仅作为阈值化状态评估。
2. EEG-EOG 融合分析，说明 EOG 是辅助模态而不是唯一信息来源。
3. 短时序 Transformer 消融，说明 `T=8` 和 1 层编码器在当前设置下较稳，过长窗口和更深层数收益有限。
