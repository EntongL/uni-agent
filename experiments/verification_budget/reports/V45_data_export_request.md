# V4.5 已有数据回传清单（给 NPU 环境 AI）

目的：让研究端独立复算并分解 shape、奖励上限/阈值、正确性/decoy 门控、硬件波动和成本的影响。本次导出只读原始运行，不新增测量、生成、训练，不修改原 gate。不要发送密钥、账号、环境变量、用户隐私、完整无关日志或模型权重。

## 1. 源目录与导出位置

原运行 `/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec`；补验 `/mnt/model/lientong/v4_runs/v4_p2audit_20261218T090130Z_0a33571`；Z 输出 `/mnt/model/lientong/v4_runs/v45_z_20261222T093720Z`。如实际路径不同按 run id 找。将可披露的已有数据整理至仓库 `experiments/verification_budget/reports/v45_export/`，保持源文件名与相对目录，避免同名覆盖。较大的块日志可无损压缩成 gzip；不要只回传聚合均值。

## 2. 必需（P0，已有就导出）

| 文件/数据 | 最低必需字段 | 来源提示 |
|---|---|---|
| `per_shape.csv` | op/group/member/code_hash、session A/B、shape ID、全部输入 shape/dtype/layout、seed、状态、误差、各候选和参考配对速度、权重 | Z `z/`，如无则原表等价字段 |
| `threshold_sweep.csv` | op/group/session、阈值、旧/新判定、D/M、方向、对应噪声证据、分母 | Z `z/` |
| `cases.jsonl` | 原训练锚点、补充输入、任务约束、参考是否通过、候选状态、失败类别、session、seed | 原/补验 p2 |
| `blocks.jsonl` | 同一配对块内参考/候选原始耗时序列、block id、调用次序、warmup、设备/会话、输入、候选键、状态 | 原/补验 p2；只有汇总就明确缺失 |
| `contracts.jsonl` | 参考算子、原任务 prompt 中与语义/形状有关的文本、输入约束、轴联动、shape 是否可变、原 shape、合法域和来源 | 原/补验 p0 |
| 生产评分逐项、候选索引 | op/group/uid/member/trajectory 或 TQ key、code hash、最终 raw reward、速度、正确性、decoy/violations、罚项、最终优势、原评分版本和可复算配置 | `trainer_advantages.json`、原评估记录、固定规则 |

保留跨表关联键；不可把另一训练组并入主组。Square matmul、LogSoftmax、Matrix vector、Sigmoid、MSELoss、HuberLoss、CrossEntropy、L1Norm、ReLU 为优先核对对象，但 P0 应尽量覆盖全部 24 题及原 17 题可判子集。

## 3. 推荐（P1）

- `costs.jsonl`：生成输入、正确性、warmup、计时、失败、切换、缓存、CPU/NPU、卡秒及计费定义。
- 已有 A/A 的原始配对块（含 Swish、GemmAddReLU 等试点），注明同一实现的 code hash、设备、shape、工作量、采集配方；没有与筛查题匹配的 A/A 就写缺失，不能把试点冒充匹配数据。
- `fixed_recipe.json`、`screen.jsonl`、`group_profile.csv`、`ablations.csv`、`action_value.csv`、原 `gate.json`、完整逐题 `ops/*.json`、`evidence_index.json`、`inventory.json`、`unresolved.csv` 等存在则附上。
- 对优先核对题附候选/参考源代码（仅项目许可范围内）或者保留代码结构证据、版本哈希和原始错误原因；保留 decoy 判定的版本与具体触发规则。不要导出无关工具轨迹。

## 4. 后续才需（P2）

response_mask、loss_mask、token logprob、KL、TQ/trajectory 对齐、过滤信息及梯度：仅 V 阶段真实反传需要；目前不要求回传完整 token 轨迹。

## 5. 导出验收

交 `manifest.json`（每文件源路径、导出相对路径、SHA-256、字节数、行数、字段、版本、脱敏说明、是否原始/聚合）及 `missing.md`（不存在、不可披露或无法关联的文件/字段，原因与替代证据）。对 24 题、17 可判、11 Dense 零、6 非零、7 未决、8 生产双通过 Dense 零做一致性检查；若不一致，保留原表及差异，不修补数据。确认会话 A/B、组成员顺序和 shape/seed 关联。只导出已有证据；若某数据未保存，不在本轮新增采集。向研究端汇报路径、清单、缺口，不自动开启 C 或 RL。
