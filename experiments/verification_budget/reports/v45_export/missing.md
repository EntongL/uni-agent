# V4.5 已有数据回传缺口

本轮按 `V45_data_export_request.md` 只读导出已保存文件。没有为回传重跑实验，也没有改写 V4 `gate.json`。

导出根目录：`experiments/verification_budget/reports/v45_export/`。清单见同目录 `manifest.json`（231 个文件，含 SHA-256、字节数、行数和字段）。

## 一致性核对

| 口径 | 期望 | 实测 |
|---|---:|---:|
| 题数 | 24 | 24 |
| 可判 | 17 | 17 |
| Dense 零优势 | 11 | 11 |
| Dense 非零 | 6 | 6 |
| 未决 | 7 | 7 |
| 生产双通过且可判中 Dense 零 | 8 | 8 |

- 差异：无。未修补原表。
- `per_shape.csv` 覆盖 19 题、912 行；会话 A/B 各 456 行。缺逐 shape 表的题：Matmul_Dropout_Softmax、RMSNorm、cumprod、Mean、HingeLoss。
- 矩阵向量乘主组仍按原判保留；另一训练组只在源 episodes 中另列，没有并入主组。
- `gate.json` SHA-256 保持 `b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300`，判定 `HOLD_REFERENCE`。

## 原命名文件缺失

| 优先级 | 缺失 | 原因与替代证据 |
|---|---|---|
| P0 | `p2/cases.jsonl` | 原运行和补验都没有写这个文件。替代：`reference_cases.jsonl`、gzip 会话 JSON、以及标注 `derived=true` 的 `derived/cases_from_sessions.jsonl.gz` |
| P0 | `p2/blocks.jsonl` | 从未落盘。替代：会话 JSON 中的 `raw_blocks`（已 gzip）和 `derived/blocks_from_sessions.jsonl.gz`。派生表不是原命名文件 |
| P1 | `p2/costs.jsonl` | 从未落盘。替代：仅参考侧的 `reference_costs.jsonl`，以及由会话占用时间派生的 `derived/costs_from_sessions.jsonl.gz` |
| P1 | 24 道筛查题的匹配 A/A | 只有四道试点题保存了 A/A（Swish、Max、FrobeniusNorm、Gemm_Add_ReLU）。筛查题没有匹配 A/A，本轮不补采 |
| P1 | 多数题的发布锚点候选复测 | 内存门跳过的锚点当时没有复测，本轮不重跑 |
| P0 | Mean / RMSNorm / Matmul_Dropout_Softmax 的会话 JSON | 设施失败只留下 attempt 日志，没有 A.json/B.json |
| P0 | cumprod 配对会话 | 源运行没有完整训练行和候选对 |
| P2 | 原始 `response_mask` / `loss_mask` / token logprob | 源运行未保存；本轮不要求 |

## 未导出内容

- 模型权重、完整 Claude/工具轨迹、Ray 运行目录、环境变量和账号信息。
- 训练反传材料留待 V 阶段。

派生 jsonl 只用于复算，字段里带 `derived=true` 和会话源路径。原始会话 gzip 才是当时写下的块日志。
