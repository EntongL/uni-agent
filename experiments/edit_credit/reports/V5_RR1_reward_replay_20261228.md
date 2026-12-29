# V5 RR1 组级 Reward Replay 报告

**执行日期：** 2026-12-28 UTC  
**分支 / commit：** `dsl_demo` / `f9e2d70d`  
**设备：** `npu:0`（测量前确认空闲；未换卡）  
**本轮停止：** `WAIT_OWNER_REVIEW`。未启动 RR2、模型生成、模型加载或 RL 训练。

| 子阶段 | 状态 | 判定 | 卡时 |
|---|---|---|---|
| RR1-A 合同、复用审计与冻结 | 完成。78 完整组中 CPU 合格 55，冻结 24 组 / 192 成员 | **RR1-A-READY** | 0 新卡时 |
| RR1-B 4 组盲化冒烟 | 完成。5 对照符合，4/4 组可判 | **GO-RR1-C**；未按新标签改奖励或样本 | 0.125 / 1.5 |
| RR1-C 主测、holdout 与离线重放 | 完成。144 应测成员全部有 A 记录；20 完整组，16 参考排序组 | **STOP-REPLAY** | 累计 3.014 / 5.18 |
| RR2 / 生成 / RL | 未启动 | 停在负责人复审 | 0 |

## 首屏结论

1. **主判定是 STOP-REPLAY。** 前置条件满足：完整组 20 ≥ 20，参考排序组 16 ≥ 12，训练器优势公式已核验，成本可核查。两个预设主比较的加权配对 95% CI 上界都低于 5pp：`Δ1 = concordance(R1-K2)-concordance(R0) = -0.93pp`（CI -4.62pp 至 +1.57pp），`Δ2 = +0.91pp`（CI +0.24pp 至 +1.57pp）。R2 相对 R0 的点估计为正且 CI 下界大于 0，但未达到 5pp GO 门槛。
2. **H1 未获支持。** 原奖励 R0 在独立 holdout 参考上的加权 concordance 已是 95.52%。固定 K2 二元门控没有提高组内排序，连续量化只提高 0.91pp。净纠错为 +8、误惩罚 FP=0，安全审计没有反向冲突，但主指标增益不足。
3. **H2 低对比，不能支持连续量化作为独立方法。** 132 个可判定测量成员里，`q_K2=0.5` 只有 1 个；R1/R2 奖励不同的组只有 1 个（预登记案例 `step4-sample13`）。`ΔQ = +1.84pp`，CI 为 0 至 +5.52pp，未满足 GO-QUANT。本轮同时标记 **HOLD-QUANT-LOW-CONTRAST**，但不改变主判定 STOP-REPLAY。
4. **本轮之后做什么？** 停止把当前正确率量化当作 RL 主方法。RR2 的多 shape 性能方向只作为后续审议，不自动投入。不重跑 P1/P2/P3，不改历史 gate。

## 分母与测量完整性

计划 24 组、192 成员。其中 48 个原失败 / decoy / 特殊分支成员保留真实 `r0`，144 个生产正确且非 decoy 成员进入测量。144/144 已测，132 可判，12 不可判：11 个 `s0_not_reproduced`，1 个 `depends_on_values`。UNKNOWN / 不可判没有改写成 0 或 1。

因此 4 组不完整，不进入主评分：`step7-sample8`、`step4-sample7`、`step7-sample9`、`step4-sample10`。完整 20 组里，4 组 `R_H` 全组同分，记 `no_reference_order`，不计入主分母：`step4-sample3`、`step3-sample0`、`step4-sample11`、`step2-sample0`。主比较有效组数是 16。

可判定成员的点状态：锚点 `s0`/`s0_reseed` 均为 132/132 通过。主测失败主要在 `plus17` 12、`plus1` 11、`minus1` 10、`half` 6。Holdout 失败主要在 `h2` 12、`h1` 8、`h3` 1；`h4` 132/132 通过。`q_H` 分布为 1.0: 120，0.75: 4，0.5: 7，0.25: 1。

有 1 个候选 A/B 复测因进程反复退出耗时很长：`step7-sample9` 的一个成员 A 4604s、B 3409s，最终 `s0` 未复现，该组因此不完整。该开销计入真实卡时，没有据此剔除样本或改协议。

## 主指标

主指标是组级 pairwise concordance，先组内平均，再按冻结 stratum weights 加权。参考是独立 `R_H = r0 * q(H)`。参考并列 pair 不进主分母。

| 臂 | 加权 concordance | 未加权 concordance | 相对 R0 加权 Δ | 配对 95% CI |
|---|---|---|---|---|
| R0 | 95.52% | 95.79% | — | — |
| R1-K1 | 94.59% | 94.34% | 与 R1-K2 相同 | — |
| R1-K2 主二元门控 | 94.59% | 94.34% | **-0.93pp** | -4.62pp 至 +1.57pp |
| R2-K2 主连续量化 | 96.43% | 95.99% | **+0.91pp** | +0.24pp 至 +1.57pp |
| R3-REF4 四点诊断 | 99.42% | 99.05% | 不同预算，不作主比较 | — |

16 个参考排序组里，13 组各臂 concordance 与 R0 相同。真正改写排序的只有 3 组：

- `step6-sample9`（原 8 人奖励均为 1.0）：R1/R2 把 concordance 从 50.0% 提到 70.6%。这是预登记案例，只作追溯，不用于选组。
- `step3-sample15`：R1/R2 把 concordance 从 82.6% 降到 65.2%。K2 失败与 holdout 排序不完全一致。
- `step4-sample13`：R0 与 R2 都是 100%，R1 降到 73.7%。这是唯一 `q_K2=0.5` 的有效分歧组。

由于 R0 加权 concordance 已是 95.52%，该冻结 frame 上任何臂相对 R0 的最大可能增益只有 **4.48pp**，低于事前 5pp GO 线。即便如此，正式 STOP 仍按第 15.6 节执行：前置充分，且两个主比较 CI 上界都 <5pp。

次分析 R1-RANDOM 相对 R0 为 -0.01pp（CI -1.85pp 至 +1.57pp）；R2-RANDOM 为 +2.47pp（CI +2.25pp 至 +2.69pp）。随机组合不能替换预注册的固定 K2 主比较，且两者都未到 5pp。敏感性参考里，R1-K2 对 `R_H_GATE` 的未加权 concordance 为 100%，对 holdout 字典序参考为 94.34%。

两个主比较都未达到 5pp，因此没有提出 GO 显著主张；Holm 校正未用于改 gate。

## 量化对比、优势与误惩罚

- `q_K2`：1.0 有 120，0.0 有 11，0.5 有 1。连续臂有效分歧不足。
- 训练器优势使用 `compute_grpo_outcome_advantage`，sample std、float32、`norm_adv_by_std_in_grpo=true`。float32 下 8 个相同 0.6 奖励仍可能给出约 0.056 的非零优势，因此“零优势组”计数不能直接等同于奖励全相同。完整 20 组中，按该实现计得的全零优势组：R0 为 1，R1/R2/`R_H` 为 0。
- 原高奖励且 holdout 未全通过的成员，R1-K2 与 R2-K2 都是 TP=8、FP=0、FN=0。净纠错 +8。误惩罚审计与主 concordance 没有出现“纠错为正但排序变差到必须 HOLD”之外的新冲突；主判定仍由 5pp / CI 规则给出 STOP。

## RR1-A / RR1-B 执行记录

RR1-A 在正式测量前冻结了合法 M 点、独立 holdout H、评分公式、24 组名单和 stratum weights。RR0 原 24 组因合同失败替换 10 组，替补原因保留。Holdout 种子为 20261229–20261232，且从未复用 P2。P2 复用经过 child/reference/seed/move/size/shape/mode/A-B 状态审计：1440 行账本中确认复用 126 点 / 21 个候选；12 点因 mode mismatch 重测；576 行 holdout 明确拒绝复用。训练器 `verl` commit `7de6697d`，`core_algos.py` SHA-256 `a54b6d81...`。RR0 使用总体标准差，与训练器最大绝对优势差 0.128，评分改用训练器公式。单测 `tests/experiments/test_rr1.py` 13/13 通过。

RR1-B 只检查测量可靠性与成本。5 个对照全部符合；4 个冒烟组全部完整可判；23/23 冒烟测量成员可判。B 卡时 0.125，低于 1.5。按冒烟 worker 的保守 15.0s 外推，剩余费用加 10% 余量后合计 0.819 卡时，低于 5.18，因此 `GO-RR1-C`。B 阶段没有运行最终 `score`，也没有按新标签改奖励、样本或协议。C 实际剩余测量高于 B 外推，主要因为 1 个反复崩溃的候选；总卡时仍低于授权上限。

## 成本

真实卡时按 worker `wall_s` 累计，**3.014460 卡时**，低于本轮新增上限 5.18。其中对照 0.023，冒烟组测量 0.110，其余组 2.881。B 阶段含对照共 0.125。191 条结果，含 39 次 B 复测。H 单独 worker 约 0.099 卡时，这是本次评测开销，不是未来训练 reward 的必需开销。worker 墙钟不能当作 kernel speedup。

历史累计在 RR1 前为 2.812 卡时。本轮新增 3.014 后，相对原 8 卡时总账约为 5.826；本轮授权口径仍是 RR1 新增 5.18，未把原余额自动并入。

## 局限

- 主比较只有 16 个参考排序组，刚过 12 组低功效保护线；完整组刚好 20。
- 4 组因 `s0` 未能复现或二次采样不一致而不完整，主结论只覆盖可完整评分的冻结组。
- 正确率量化几乎没有部分通过，H2 对比不足。
- R0 已经很高，5pp 绝对提升在本 frame 上不可达。
- 本轮只测正确性，速度项仍是原 `s0` 生产奖励，不是跨 shape 性能。
- 独立 H 是选定的泛化效用参考，不是训练后真实泛化的充分证据。

## 未做事项

- 未启动 RR2、模型生成、权重加载或 RL 更新。
- 未改 `verl`、生产 run、归档、P1 原数据、RR0 计划或历史 P1/P2/P3/RR0 字段与 gate。
- 未 git commit。工作区原有 `.gitignore` 与 `verl` 改动保持原样。
- 仓库回传文件不含候选代码和 holdout 具体尺寸。

## 路径、命令与哈希

冻结与原始测量目录：`/mnt/model/lientong/v4_runs/rr1_20261228T093858Z_f9e2d70d`

| 文件 | SHA-256 |
|---|---|
| `rr1_frozen.json` | `b023a52d79db724f2cb44e03658a1e154eb83c76aa6ee5a8b87c2206054e7b1e` |
| `rr1_jobs.jsonl` | `2b8e484aacf5f3930b2de59e15644a494f7c3a95e5440d79c754d7fcf7235a92` |
| `rr1_groups.jsonl` | `8032a304745178ebe30ad803d9e9be9e1547ef5c000ba674ff76667a7a6cacd5` |
| `rr1_reuse_ledger.jsonl` | `00fa054b08053c7977ac11cd3e198e6d6402eeecf87fce79bb8fab0ca79de23b` |
| `rr1_score_ledger.jsonl` | `d74868c49f77aa90ed77a39e363f50227b39d93e07d2f7016eb82c9c251b6131` |
| `rr1_budget.json` | `2bd5976acd60374221aeae8280720abdf4c841d0fac75ecfc518131503496967` |
| 仓库 `pilot/rr1_preflight_20261228.json` | `41f20db693e26977cceb4b361452aeae06f8486cfb5c0e45e5871c7f9c9329e9` |
| 仓库 `pilot/rr1_smoke_cost.json` | `3a45210d906ee17f687c41253f03922995efa2560542e1681f3fabf644f00519` |
| 仓库 `pilot/rr1_summary.json` | `5749d816d02249e9f7e6a6d578152fef68a3e52bdd933783f2277bbf3d28145f` |
| 仓库 `pilot/rr1_group_metrics.jsonl` | `4fd7be3acca8dcc2b7d79a14e5d75ed9359384e943bb30f0102d868629a250e2` |
| 仓库 `pilot/rr1_member_rewards.jsonl` | `7b67e2fed699d686e7e557ea8489a836fd90ef3a136dded4ee83f13b06589381` |

历史只读哈希保持不变：RR0 plan `ac6ee7ae...`，RR0 groups `b668bdd4...`，P2 jobs `189381bd...`，归档 `1ca7a0f5...`。

```bash
PYTHONPATH=verl:. python3 -m experiments.edit_credit.reward_replay_rr1 prepare \
  --out /mnt/model/lientong/v4_runs/rr1_20261228T093858Z_f9e2d70d --seed 20261228

PYTHONPATH=verl:. python3 -m experiments.edit_credit.reward_replay_rr1 measure \
  --out /mnt/model/lientong/v4_runs/rr1_20261228T093858Z_f9e2d70d \
  --phase smoke --device npu:0 --backend npu --max-hours 1.5 --total-cap 5.18

PYTHONPATH=verl:. python3 -m experiments.edit_credit.reward_replay_rr1 measure \
  --out /mnt/model/lientong/v4_runs/rr1_20261228T093858Z_f9e2d70d \
  --phase remaining --device npu:0 --backend npu --max-hours 5.18 --total-cap 5.18

PYTHONPATH=verl:. python3 -m experiments.edit_credit.reward_replay_rr1 score \
  --out /mnt/model/lientong/v4_runs/rr1_20261228T093858Z_f9e2d70d
```

脚本：`experiments/edit_credit/rr1_contract.py`、`rr1_score.py`、`reward_replay_rr1.py`。测试：`tests/experiments/test_rr1.py`。

**下一步：** `WAIT_OWNER_REVIEW`。RR2 与任何 RL 对照都需要新的书面授权。
