# V5 P1–P3 执行报告｜跨 shape 扩样、独立复核与测点信息量

**执行日期：** 2026-12-25 UTC  
**分支 / commit：** `dsl_demo` / `079f1d82`  
**设备：** `npu:0`（测量前确认空闲；未停其他进程，未换卡）  
**本轮停止：** P1 完成、P2 因源 run 缺失受阻、P3 完成。未启动 Reward Replay、Q1b、B2/B3、逐步信用或任何训练。

| 任务 | 状态 | 判定 | 卡时 |
|---|---|---|---|
| P1 formal-h2 扩至 300 | 完成。300/300 已测，284 可判，32 失败 | **HOLD-SHAPE** | 新增 1.298；含旧 120 共 2.307 / 8 |
| P2 sow-onpolicy-grpo-20261221_035225 | 受阻。源 run 不在本机 | 无独立失败率；不改 P1 gate | 0 |
| P3 等预算测点 | 完成。策略在 P1 新测前冻结；确认集 22 个 oracle 失败 | **GO-BASELINE / HOLD-METHOD** | CPU |

## 四个问题

1. **跨 shape 漏判是否具有足够的问题规模？**  
   有可判定的问题规模，但未达到 GO-SHAPE。step 10 主样本 300 题、284 可判（≥225），加权失败率 **9.97%**（95% CI 6.68%–13.66%）。点估计落在 5%–<10%，区间跨过 10%，因此是 HOLD-SHAPE，不是 GO，也不是 STOP。失败覆盖 6 族；32/32 在 `plus17` 上失败。这是单 shape 奖励未保证跨 shape 迁移的诊断，不是任务合同违约。

2. **该现象是否在独立 run 中复现？**  
   本轮无法回答。计划中的 `qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225` 不在 `/mnt/model/linkst/ascend-rl/uni-agent/var/runs/`，本机也未找到同名目录。附近 2026-12-15/16 的 sow-onpolicy run 只有 1–2 步，按计划不能替换。P2 单独记为 blocked，未与 P1 合并。

3. **结构感知选点是否优于随机选点及强固定选点基线？**  
   确认集上 STRUCTURE 优于 RANDOM，但没有超过强固定基线 FIXED-BOUNDARY。主比较 K=2：oracle 失败 22 题；STRUCTURE 召回 22/22=100%，RANDOM 期望召回 92.4%，配对差 95% CI [0.030, 0.129]；FIXED-BOUNDARY 也是 100%，STRUCTURE−FIXED-BOUNDARY 为 0，CI [0, 0]。因此不是 GO-METHOD。

4. **下一阶段是否值得开展 Reward Replay 实验？**  
   本轮不自动启动。P1 是 HOLD-SHAPE，P2 未复现，P3 只支持把冻结的固定边界点当作强 baseline，不支持结构选点的新颖性。是否做离线 Reward Replay 由负责人决定；若做，对照应包括生产单 shape、固定多 shape 和同预算随机点，而不是直接上 RL。

## P1 主结果

历史 prompt 未要求动态 shape。主口径仍是：`s0` 与 `s0` 换数据都通过，额外 shape 在两次隔离进程中均失败，且参考实现正常。宽容差 atol 1e-3。不可判不计为通过。

| 样本 | 计划 | 已测 | 可判 | 失败 | 不可判 | 加权失败率 | 加权 95% CI | 原始可判失败率 | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| 旧 120（只读复用） | 120 | 120 | 114 | 10 | 6 | 8.82% | 3.25%–15.12% | 8.77% | 4.83%–15.40% |
| 同 step 追加 | 180 | 180 | 170 | 22 | 10 | 10.80% | 6.68%–15.58% | 12.94% | 8.70%–18.82% |
| **step 10 合计（主估计）** | **300** | **300** | **284** | **32** | **16** | **9.97%** | **6.68%–13.66%** | **11.27%** | **8.10%–15.47%** |
| 跨 step 补充 | 0 | 0 | — | — | — | — | — | — | — |

不可判 16：`s0` 不能复现 12、换数据失败 3、worker 失败 1。未加权保守边界：失败/实测 = 10.67%，(失败+不可判)/实测 = 16.00%。

step 10 已凑满 300 个不同任务，未做跨 step 补充。loss 族 frame 只有 8，实测 6，缺口由 elementwise 补齐。实测族分布：elementwise 135、softmax 39、norm 40、reduce 40、gemm 40、loss 6。可判失败：elementwise 8/130、softmax 5/39、norm 4/36、reduce 6/37、gemm 8/37、loss 1/5。

来源按 provenance / 训练验证题单标注，未按题名猜测，也未因结果删除 unknown 或验证题。可判来源：train 1/7、validation 4/47、unknown 27/230。train 已确认子集太小，只作敏感性描述。

失败类型（32 题）：数值不符 26、输出 shape 不符 4、非有限输出 1、编译失败并伴数值失败 1。4 个 shape 不符题在四个额外点上全部失败。单点检出（相对本次四点联合）：half 13、plus1 29、minus1 18、plus17 32。这些数不是全集缺陷召回率。

额外 seed 复核（seed+100003，两次隔离进程）单列，不改主口径：追加集 36 题（22 失败 + 约 10% 通过）全部可判，22 个失败全部复现，通过题 0 翻转；旧 120 的 15 题（10 失败 + 5 通过）同样 10/10 复现、0 翻转。新 seed 下 `s0` 与 `s0` reseed 均通过。

旧 pilot 与仓库 `pilot/summary.json` 哈希未变：jobs `039353bcafa6fa0df34138d05294753b37d7bb53b38cfe823bef7ebca01baefd`，summary `da99fb325bfb5b804aafd52b37c98834c89fbfb88f0b447204e655037ccda2e3`。

## P2 独立复核

源路径缺失，未冻结、未测量、未写独立 pilot。交付 `pilot/sow_onpolicy_independent_summary.json`，`run_found=false`，可判 0，功效不足。P2 不触发也不修改 P1 的 GO/HOLD/STOP。

## P3 测点信息量

策略在 P1 首次新增 NPU 测量前冻结：`pilot/shape_policies_frozen.json`，时间 2026-12-25T09:48:32Z。开发集是旧 120，确认集是 P1 追加 180，不含旧 120。P2 外部集缺失。K=1/2/3，主比较 K=2。四点联合失败是 4-point oracle，不是真实全集。

开发集特征覆盖 97.5%，fallback 2.5%。确认集覆盖 99.4%，fallback 0.6%。确认集 STRUCTURE 在 K=2 的选点：`plus17+plus1` 160 题，`plus17+half` 18 题，`half+plus17` 2 题，与 FIXED-BOUNDARY 高度重合。

确认集（22 个 oracle 失败，功效足够）：

| K | RANDOM 召回 | FIXED-SCALE | FIXED-BOUNDARY | STRUCTURE |
|---|---:|---:|---:|---:|
| 1 | 73.9% | 40.9% | 100% | 100% |
| **2** | **92.4%** | **95.5%** | **100%** | **100%** |
| 3 | 98.9% | 95.5% | 100% | 100% |

K=2 配对差：STRUCTURE−RANDOM 均值 0.076，CI [0.030, 0.129]；STRUCTURE−FIXED-SCALE 均值 0.045，CI [0.000, 0.136]；STRUCTURE−FIXED-BOUNDARY 均值 0，CI [0, 0]。

成本：旧 120 无逐点耗时，标 `cost_unavailable`。追加集有逐点耗时。K=2 在 170 道可判追加题上，所选点平均秒数约为 RANDOM 1.08、FIXED-BOUNDARY 1.54、STRUCTURE 1.57、FIXED-SCALE 1.80；不含共享的 `s0`/`s0` reseed 与进程启动。K 是输入个数预算，不是硬件时间预算。STRUCTURE 与 FIXED-BOUNDARY 召回相同，成本接近，不能据此宣称结构选点更省。

`shape_policy.py` 在冻结后有过编辑（分析入口），冻结时脚本哈希 `6f251382b79227234ac1ab66d265093359b93eadfece82060a399a36737c13ba`，当前 `d5c413d98a2f7c73359a842b8589c687bca13116e68ac3fd22e9097781ae5bc2`。用当前脚本重算开发集 120 题排序，与冻结排序 0 处不一致。确认标签未用于改策略。

## 实际命令

均在 docker `uni-agent-demo`、仓库 `/mnt/model/lientong/uni-agent-dsl-demo` 执行。

```bash
python3 -m experiments.edit_credit.cudallm_pilot --freeze-policies \
  --extend-from /mnt/model/lientong/v4_runs/cudallm_pilot_qwen38-27b-cudallm-formal-h2_step10

python3 -m experiments.edit_credit.cudallm_pilot --extend-from \
  /mnt/model/lientong/v4_runs/cudallm_pilot_qwen38-27b-cudallm-formal-h2_step10 \
  --target-total 300 --pilot /mnt/model/lientong/v4_runs/cudallm_pilot_formal_h2_extend300_20261225T095224Z_079f1d82 \
  --dry-run

python3 -m experiments.edit_credit.cudallm_pilot --extend-from \
  /mnt/model/lientong/v4_runs/cudallm_pilot_qwen38-27b-cudallm-formal-h2_step10 \
  --target-total 300 --pilot /mnt/model/lientong/v4_runs/cudallm_pilot_formal_h2_extend300_20261225T095224Z_079f1d82 \
  --device npu:0 --max-hours 4 --backend npu

python3 -m experiments.edit_credit.shape_policy --analyze \
  --frozen experiments/edit_credit/pilot/shape_policies_frozen.json \
  --dev-rows /mnt/model/lientong/v4_runs/cudallm_pilot_qwen38-27b-cudallm-formal-h2_step10/summary.json \
  --confirm-rows experiments/edit_credit/pilot/formal_h2_extend300_rows.jsonl
```

第一次未测量冻结目录 `...20261225T094828Z_079f1d82` 在启卡前删除：别名去重误删同 op 会话，且只用剩余 frame 权重会把 loss 权重置零。有效冻结是 `...20261225T095224Z_079f1d82`，jobs SHA-256 `5d2225f5dc66247bd3aadf0cfb0897acdc8a32e48825e97943cc3d97f536d037`。

P2 命令未执行，因为 `find_sow_run()` 返回空。

## 单测

`python3 -m pytest -q tests/experiments/test_cudallm_pilot.py tests/experiments/test_cudallm_followup.py tests/experiments/test_shape_policy.py`  
**29 passed**。

## 路径与哈希

原始测量：`/mnt/model/lientong/v4_runs/cudallm_pilot_formal_h2_extend300_20261225T095224Z_079f1d82/`  
旧 pilot 只读：`/mnt/model/lientong/v4_runs/cudallm_pilot_qwen38-27b-cudallm-formal-h2_step10/`

| 文件 | SHA-256 |
|---|---|
| `pilot/formal_h2_extend300_summary.json` | `e9ef9c328c3d0dd2e7e21844792d04fa7ea5c6faf5b4856c3065646c602fb2c2` |
| `pilot/formal_h2_extend300_rows.jsonl` | `42eb1a0bf60c2a3acb384b02ed6da714bc26936dac8dd706b8cf3c2b5137cce2` |
| `pilot/sow_onpolicy_independent_summary.json` | `715e63a87bbd13e1e4d0a086b9b2f59cd4accd53c6fd8c160bc2d5b1efd2b27e` |
| `pilot/shape_policies_frozen.json` | `ec924933a15f89093ce5ca8aa7c6cd446306bfcc372aed590919ee455ecbf1a9` |
| `pilot/shape_policy_analysis.json` | `b4c578a3c499d550e43e803991970734299f9c0a68a5b1e1663e38352c6fe4af` |
| `pilot/summary.json`（旧，未改） | `da99fb325bfb5b804aafd52b37c98834c89fbfb88f0b447204e655037ccda2e3` |

未提交修改保留：`.gitignore`、`verl`。本轮新增/修改仅 `experiments/edit_credit/` 与 `tests/experiments/`。未做 git commit。

## 未做与下一步

- 未找到 P2 源 run，独立复现未做。
- 未启动 Reward Replay、Q1b、B2/B3、C1 验收、模型加载或训练。
- 建议负责人确认：HOLD-SHAPE 是否接受；是否补齐 P2 源 run 后再做独立复核；若进入离线 Reward Replay，是否以固定边界多 shape 为强 baseline。本执行停在此处。
