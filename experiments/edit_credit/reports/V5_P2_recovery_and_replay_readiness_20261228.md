# V5 P2 恢复、外部复核与 Reward Replay 准备报告

**执行日期：** 2026-12-28 UTC  
**分支 / commit：** `dsl_demo` / `62fd06a4`  
**设备：** `npu:0`（测量前确认空闲；未停其他进程，未换卡）  
**本轮停止：** `WAIT_OWNER_REVIEW`。未启动 RR1、模型生成、模型加载或 RL 训练。

| 任务 | 状态 | 判定 | 卡时 |
|---|---|---|---|
| P2-R 独立 run 恢复与测量 | 完成。83/83 已测，81 可判，7 失败 | **P2-SUPPORTIVE**，同时 **low-power**（可判 81 < 90） | 新增 0.505 / 2；累计 2.812 / 8 |
| P3-E 冻结策略外部复核 | 完成。CPU 离线；未改 STRUCTURE，未改历史 gate | 历史 **GO-BASELINE / HOLD-METHOD** 保持；P2 外部 7 个 oracle 失败，只作描述 | CPU |
| RR0 组级 Reward Replay 准备 | 完成。78 个完整组，冻结 24 组 | **READY-FOR-OWNER**；RR1 **NOT_AUTHORIZED** | 0 新卡时 |
| P1 / 原 P3 | 未重跑 | **HOLD-SHAPE**；**GO-BASELINE / HOLD-METHOD** | 0 |

## 四个结论

1. **独立 sow-onpolicy run 是否复现跨 shape 失败？**  
   复现。全量合格 frame 与严格非重合子集相同：83 计划、83 已测、81 可判、7 失败。加权失败率 **8.67%**（95% CI 3.61%–14.97%），原始可判失败率 **8.64%**（Wilson 95% CI 4.25%–16.78%）。方向与 P1 一致：7/7 失败在 `plus17` 上失败，6/7 在 `plus1` 上失败。额外 seed 复核 12/12 可判，7 个主失败全部再次失败，5 个抽样通过未翻转。可判不足 90，且外部失败只有 7 个，因此记 low-power，不宣称统计显著。P1 仍为 HOLD-SHAPE，P1/P2 百分比不合并。

2. **冻结的固定边界基线在 P2 外部集上是否仍强？**  
   是，但样本不足。P2 严格非重合集 7 个四点 oracle 失败：K=1 的 `plus17` 与 K=2 的 `plus17`/`plus1` 都检出 7/7。STRUCTURE 与 FIXED-BOUNDARY 同为 100%，配对差 0。失败少于 20，只作描述性外部复核。原确认集复算仍为 RANDOM 92.42%、FIXED-SCALE 95.45%、FIXED-BOUNDARY 100%、STRUCTURE 100%。STRUCTURE 相对确认集的排名未写入原冻结文件，结构相关结论不能当作完全独立预冻结重放。

3. **原 GRPO 组能否重建，RR1 是否具备离线条件？**  
   能重建主分析所需完整组。step 2–7 共 800 个对齐会话、112 个见到的组，其中 78 个完整 8 人组；34 个不完整组已单列，未跨 step/跨 prompt 拼接。完整组成员 logged reward 与重建公式在 1e-6 内全部匹配；15/78 组全员同分、优势为零。按 seed 20261228 冻结 24 组。P2 只能复用 14 个同候选通过成员，其余 127 个通过成员必须补测。RR1 粗估约 5.7 卡时，含四点主测、holdout、对照；该数字不是授权。

4. **本轮之后做什么？**  
   停在负责人复审。RR1 需要另行批准设备和新增卡时。不自动开展 RR1、新 NPU 测点、模型生成或训练。

## 本轮未做

- 未重复 P1，未重新优化 STRUCTURE，未改 P1/P3 历史 gate。
- 未启动 RR1、holdout 测量、模型生成、权重加载或 RL 更新。
- 未改 `verl`、生产 run、归档、P1 原数据或冻结策略文件。
- 未 git commit。工作区原有 `.gitignore` 与 `verl` 改动保持原样。

## 路径、命令与哈希

归档：`/mnt/model/lientong/v4_runs/qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225.tar.gz`  
大小 324454187 字节，SHA-256 `1ca7a0f5e532b0e843e2f1f25d81985c1196171da52b8343c8deecadf617962d`，59080 个成员；无绝对路径、`..`、链接或特殊设备项。原归档未改。

恢复目录：`/mnt/model/lientong/v4_runs/p2_restore_20261228T061143Z/qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225`

P2 pilot：`/mnt/model/lientong/v4_runs/cudallm_pilot_sow_onpolicy_p2_20261228T062751Z_62fd06a4`  
jobs `189381bdba72927eab2bc839cf2b9fc8e7923da67edfb06f0461e3e92c92e9da`  
frozen `5a85e61ffed0b0ac57fa08a64260b2459ba981c494abd838378e9bbb457a8300`  
rankings `3a64aefd46d0788320fed34d537ffa736bcb7e8f20d4f273570fc2416218d81a`

```bash
python3 -m experiments.edit_credit.cudallm_pilot \
  --run-dir /mnt/model/lientong/v4_runs/p2_restore_20261228T061143Z/qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225 \
  --steps 2 3 4 5 6 7 --all-eligible \
  --pilot /mnt/model/lientong/v4_runs/cudallm_pilot_sow_onpolicy_p2_20261228T062751Z_62fd06a4 \
  --dry-run

python3 -m experiments.edit_credit.cudallm_pilot \
  --run-dir /mnt/model/lientong/v4_runs/p2_restore_20261228T061143Z/qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225 \
  --steps 2 3 4 5 6 7 --all-eligible \
  --pilot /mnt/model/lientong/v4_runs/cudallm_pilot_sow_onpolicy_p2_20261228T062751Z_62fd06a4 \
  --device npu:0 --backend npu --max-hours 2 --extra-seed

python3 -m experiments.edit_credit.p3_export \
  --p2-pilot /mnt/model/lientong/v4_runs/cudallm_pilot_sow_onpolicy_p2_20261228T062751Z_62fd06a4 \
  --out /mnt/model/lientong/v4_runs/p3_export_20261228T070800Z

python3 -m experiments.edit_credit.reward_replay \
  --run-dir /mnt/model/lientong/v4_runs/p2_restore_20261228T061143Z/qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225 \
  --p2-summary experiments/edit_credit/pilot/sow_onpolicy_independent_summary_r2.json \
  --out /mnt/model/lientong/v4_runs/rr0_20261228T071200Z
```

历史文件哈希未变：旧 jobs `039353bc...`，扩样 jobs `5d2225f5...`，旧 summary `da99fb32...`，blocked P2 summary `715e63a8...`，冻结策略 `ec924933...`，原 P3 分析 `b4c578a3...`。

## P2-R 分母与结果

恢复后 step 2–7 会话 128/128/128/160/128/128 = 800。通过且非 decoy 610，未通过 186，decoy 52，无 final 4。评测重合剔除 8。合同拒绝：无合法轴 20，参考实现拒绝新值 1，s0 非有限或不确定 1。合格 83，全部来源 unknown。与 P1 旧 120 / 新增 180 / 合计 300 的重合均为 0，因此全量独立集与严格非重合集相同。

| 口径 | 计划 | 已测 | 未测 | 可判 | 失败 | 不可判 | 待复测 | 加权失败率 | 加权 95% CI | 原始可判失败率 | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 全量独立 run | 83 | 83 | 0 | 81 | 7 | 2 | 0 | 8.67% | 3.61%–14.97% | 8.64% | 4.25%–16.78% |
| 严格非重合 | 83 | 83 | 0 | 81 | 7 | 2 | 0 | 8.67% | 3.61%–14.97% | 8.64% | 4.25%–16.78% |
| 与 P1 300 重合 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — | — |

不可判 2：`s0` 不能复现 1，依赖输入值 1。未加权：失败/实测 = 8.43%，(失败+不可判)/实测 = 10.84%。各族可判/失败：elementwise 43/3，gemm 15/1，loss 1/0，norm 11/1，reduce 8/1，softmax 3/1。单点检出：half 2，plus1 6，minus1 5，plus17 7。

5 个对照行为与已知结果一致后才进入主测。协议沿用 P1：原 `s0`、换数据、CPU 合法轴、half/+1/-1/+17、atol 1e-3、隔离 A/B、失败两次都错才计失败。排序在标签揭示前冻结，labels_used=false。

额外 seed：12 题全部完成。7 个主失败全部复现；5 个 hash 抽取的主通过样本未翻转。附加 seed 不覆盖主标签。

解释规则：主加权率 ≥5%，严格非重合子集有可复现跨 shape 失败，方向与 P1 一致，故 **P2-SUPPORTIVE**。可判 81 < 90，外部失败 7 < 20，同时记 low-power。

## P3-E

原 P3 gate 不改。确认集与 P2 外部集分别导出到共享盘：

- `/mnt/model/lientong/v4_runs/p3_export_20261228T070800Z/p3_dev_replay_rows.jsonl` `c5e7b7ed...`
- `/mnt/model/lientong/v4_runs/p3_export_20261228T070800Z/p3_confirm_replay_rows.jsonl` `f6b1c5fc...`
- `/mnt/model/lientong/v4_runs/p3_export_20261228T070800Z/p3_external_replay_rows.jsonl` `3c25cd94...`
- `/mnt/model/lientong/v4_runs/p3_export_20261228T070800Z/shape_policy_replay_analysis.json` `9a4dc095...`

开发集 120 题排序来自原冻结文件。确认集 180 题的 STRUCTURE 排序未写入原冻结文件，本次仅按静态代码重算，因此结构相关确认结论标为不可完全独立重放。FIXED-BOUNDARY 与 RANDOM 可由真实失败集合独立复算，确认集 K=2 与历史一致。P2 外部 83 题排序在测量前冻结，fallback 0。成本仅有部分 point_times，端到端卡秒记为 partial。即使 P2 上 STRUCTURE 与固定边界打平，也不改 GO-METHOD。

## RR0

训练配置：`rollout_n=8`，`adv_estimator=grpo`，`norm_adv_by_std_in_grpo=true`，奖励模式 `correctness_speedup`。重建公式：decoy 0；正确且 speedup 有限时 `0.6+0.4*clip(log(speedup)/log(3),0,1)`；编译失败但未通过 0.05；其他失败 0。另冻结一条生产特殊分支：`VERIFIER_PROTOCOL` 或 `eval_completed=false`，且 acc=0 或 speedup 缺失时，保留 logged 0.0。完整组优势用 logged reward 按总体标准差和 eps 1e-6 复算。`train.yaml` 未单独写出 GRPO epsilon，沿用 1e-6。

不完整 34 组：step 5 的 16 个 9 人重复 rollout 组、16 个单成员组，以及 2 个缺 final/reward 的组。不完整组不进入主抽样。

冻结 24 组覆盖同分/分散、各族。78 个完整组全部为 P1 非重合。24 组成员 192，其中 P2 可复用同候选 14，必须补测或未覆盖 178；通过且非 decoy 成员中可复用 14、待测 127。缺测值不当作通过。

RR1 公式已预注册：R0 原奖励，R1-FIXED，R2 连续量化，R3-REF4 诊断参考；失败/decoy 保持原分。独立 holdout 仍须在新标签前冻结。粗估 5.7 卡时，假设每 worker 40 秒，含对照与 holdout。该估算不是 RR1 授权。

## 测试与异常

- 启卡前 followup / RR0 相关单测 38 通过。
- P3 排序接入后，`test_shape_policy.py`、`test_reward_replay.py`、`test_cudallm_followup.py` 共 24 通过。
- 奖励公式补上 verifier protocol 分支后，RR0 单测 3 通过。
- 首次公式重建把 1 个 `VERIFIER_PROTOCOL` 成员算成 nan；核定生产日志后按特殊分支保留 0.0，未改生产公式去凑一致。
- 合格样本 83 < 90，P2 与 P3 外部复核都标 low-power。
- 来源全部 unknown，不能把这 83 题写成训练或验证分层结果。

## 回传文件

- `experiments/edit_credit/pilot/p2_recovery_manifest_20261228.json`
- `experiments/edit_credit/pilot/sow_onpolicy_independent_summary_r2.json`
- `experiments/edit_credit/pilot/sow_onpolicy_independent_rows_r2.jsonl`
- `experiments/edit_credit/pilot/p2_extra_seed_r2.json`
- `experiments/edit_credit/pilot/shape_policy_external_r2.json`
- `experiments/edit_credit/pilot/shape_policy_replay_audit_r2.json`
- `experiments/edit_credit/pilot/reward_replay_plan.json`
- `experiments/edit_credit/pilot/reward_replay_groups.jsonl`
- `experiments/edit_credit/pilot/reward_replay_dry_run.json`
- `experiments/edit_credit/pilot/v5_shape_state.json`

原始 jobs、逐点测量、候选/参考与恢复数据留在上述共享盘目录。历史 `sow_onpolicy_independent_summary.json` 仍为首次 blocked 记录。

## RR1 建议

P2-SUPPORTIVE 支持继续审议 RR1，但 P2 低功效、P3 外部失败不足 20、RR1 仍需独立 holdout 与约 5.7 卡时量级的新测量。建议负责人先审 24 组冻结清单、测量缺口和卡时，再决定是否授权 RR1。本执行在 `WAIT_OWNER_REVIEW` 停止。
