HOLD_REFERENCE（A 段）

# P2 close｜Q0 A 段离线统计

补验目录 `/mnt/model/lientong/v4_runs/v4_p2close_20261224T030920Z_09a1a77`。原 gate SHA-256 `b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300`，未改写。
B 段崩溃归因与 Batched matmul 复测未跑。正式判定按 v4 第 4.3 节从数据计算，不照抄预期。

## 第 1 项｜零卡对照（17 道可判题）

比较生产优势 `p2/trainer_advantages.json` 与密集 R_cal 参考（会话 A，零优势阈值 1e-6）。

| 口径 | 符号不一致 | 生产非零且密集零 | 生产零且密集非零 | 反号 | 错误实现正优势 | 噪声放大 |
|---|---:|---:|---:|---:|---:|---:|
| 仅数值 | 14 | 10 | 2 | 2 | 5 | 3 |
| 含 decoy | 10 | 7 | 2 | 1 | 5 | 3 |

仅数值核对值：符号不一致 14（10/2/2），错误正优势 5，噪声放大 3（LogSoftmax、Matrix scalar、ReLU）。

### 与核对值的差异

脚本重算与核对值一致。

### 错误正优势分列

- 与跨 shape 有关：level1/9_LogSoftmax.py, level2/1_Square_matrix_multiplication_.py
- 双失败部分分或 decoy：level3/3_Gemm_BatchNorm_GELU_ReLU.py, level2/10_CrossEntropyLoss.py, level2/7_BatchNorm.py

含 decoy 口径把生产 decoy 成员在密集表上改记为失败后再算优势。CrossEntropy 与 HuberLoss 的门控差异单列，不算作 shape 效应。

## 第 4 项｜两种复用口径

| 口径 | 来源 | 可判 | 未决 | 判定 |
|---|---|---:|---:|---|
| 严格（v4 第 4.0 节） | 第一次补验 reuse.csv，26 题 diagnostic_only | 0 | 24 | HOLD_REFERENCE |
| 宽松 | 第二次补验 screen.jsonl | 17 | 7 | HOLD_REFERENCE |

Min reduction 记为 F3 在冻结预算下不可行（`f3_prefix_exceeds_frozen_budget`）。
用户提示中的动态证据仍是 0 题。严格口径下这 17 题只能算描述性结果。

## 未跑的 B 段项

- 第 2 项崩溃归因：未跑。
- 第 3 项 Batched matmul large-1 复测：未跑。

原 gate 仍为 `HOLD_REFERENCE`。本报告首行在 B 段完成前保持 `HOLD_REFERENCE（A 段）`。

