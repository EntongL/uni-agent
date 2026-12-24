# V5 A 段第三轮摘要｜仓库清理、隐藏点外置、Q1b 启动链路与 cudaLLM 复核

**状态：A 段第三轮任务已做完，停在第 12 节第 7f 步。** 未占 NPU，未执行候选代码，未加载模型权重，未启动 B 段，未提交。未修改 `task.py` 与 verl `trainer_base.py`。候选代码和隐藏 shape 未写入仓库。第一轮 `A_summary.md` 与第二轮 `A_summary_r2.md` 未改。

按执行入口第 9 条与第 12 节 7a–7f 执行。分支 `dsl_demo`，commit `ce724ce7b55c65e8d7cdcdb88c87ebb0ed1f68e2`。verl 子模块 `7de6697d139aac7c6c626fb3d94ddd4433fca985-dirty`。

## 1. 7a 仓库清理｜完成

- `experiments/edit_credit/q1/code/` 已移到 `/mnt/model/lientong/v4_runs/edit_credit_q1_code/`，共享盘 42289 个文件。仓库工作树该目录文件数为 0。
- `q1/versions.jsonl` 共 48242 行。其中 45643 行 `code_path` 已改为共享盘路径，0 行仍指向仓库内 `q1/code/`。其余 2599 行没有 `code_path`，与第二轮无法恢复或无代码版本一致。哈希未改。
- `.gitignore` 已加入 `experiments/edit_credit/q1/code/`、`experiments/edit_credit/q1b/artifacts/`、`experiments/edit_credit/q1b/sealed/`、`experiments/edit_credit/q1b/cpu_reference_checks.jsonl`。
- 已 `git rm` 仓库根目录重复的 `reports/A_summary.md`。未改写历史，未提交。

## 2. 7b 隐藏点作废并外置｜完成

- 旧隐藏点已作废。公开示例 \(s_0\) 不变。
- 新隐藏点种子 `20261225`，目录 `/mnt/model/lientong/v4_runs/q1b_sealed_20261224T090747Z/`，权限 `700`。仓库只保留 `q1b/hidden_manifest.json` 中每题 11 个隐藏点的数量和 SHA-256。
- 已 `git rm` `q1b/sealed/` 与含隐藏 shape 的 `q1b/cpu_reference_checks.jsonl`。CPU 参考检查明细只留在仓库外密封目录。仓库内公开检查写在 `q1b/cpu_reference_public.jsonl`。
- 27 题 CPU 参考检查通过。工作树泄漏扫描 0 命中。扫描范围包括提示、参考、`agent_visible/`、合同、清单和 `experiments/edit_credit/`。
- 记录差异：当前隐藏 shape 表的生成不随种子改变具体尺寸，换种子主要重标 tensor seed。未自行改 shape 规则。旧点已作废，新点仍只存在仓库外。

## 3. 7c Q1b 启动链路｜完成到 parquet 与预检

`launch_q1b.sh` 在 A 段只构建数据、解析配置、做启动前检查，然后停止。未加载模型，未起 Ray，未占 NPU。

Dry-run 目录：`/mnt/model/lientong/v4_runs/q1b_20261224T091058Z/`。

| 文件 | 行数 | 每题回复数 | 会话数 |
|---|---:|---:|---:|
| `batch1_dynamic.parquet` | 27 | 2 | 54 |
| `batch2_dynamic.parquet` | 27 | 4 | 108 |
| `batch2_original.parquet` | 15 | 2 | 30 |

动态合同组与原提示组分成不同文件。导出目录和日志目录都在该 run 目录下，不在仓库内。配置写入 `max_turns=12`、`V4_STOP_BEFORE_UPDATE=1`。

启动前检查：

- 必须通过的项全部通过：隐藏点目录、导出目录、日志目录均在仓库外，模型路径存在。
- 预期不通过并已如实记录：B 段授权表未填；提交树仍无 `artifact_export_dir` 与三个 `V4_*` 开关。
- `ready_to_start_b2=false`。

`audit_agent_access.py` 已在冻结 27B 的 58 个会话上试跑。2 个会话命中，都是 P2 中的 `find /`。这是基线，不从历史 Q1 分母中删除。

本 dry-run 在当前工作树解析配置，**依赖未提交补丁**。工作树 `task.py` SHA-256 `f4cf499f…`，verl `trainer_base.py` `f15ba780…`。本轮没有改这两个文件。

## 4. 7d 真实测量与新口径评分｜完成，仅假后端

`measure_edits.py` 以导入方式复用 `p2_measure.py` 的 `_median`、`BLOCKS`、`WARMUP`、`REPS`。实现了块内参考、父、子交错，只检查指定设备是否空闲，单条修改可隔离进程，上限 600 秒，`low_blocks` 标记，以及 \(s_0\) 峰值内存估算。NPU 后端在未授权时直接拒绝。

A 段只用 CPU 假后端。`q2/dry_measure.json`：假后端、未占 NPU、未执行候选代码，交错顺序为 reference/parent/child，8 个完整块。

`score_edits.py` 已按 2026-12-24 口径修改：GO-A 样本量、题数、族数和符号不一致率只统计 \(u^{(1)}\ne0\) 的可判修改；漏记率只做诊断，不设门槛。

## 5. 7e cudaLLM｜完成

### 逐步状态分类

交付 `reports/Q1_cudallm_steps.md` 与 `q1/cudallm_step_status.json`。只读轨迹和日志，不读权重，不改 run 目录。

设施计数只统计真实故障：Gateway、sandbox 启动失败、KernelGYM 设施错误、超时、上下文耗尽。提示词里的 KernelGYM 字样、候选 `RUNTIME_ERROR`、以及因未写出 kernel 导致的 `eval_completed=false`，都不记为设施故障。设施会话占比 ≥0.30 标为设施故障；设施正常且零 Write 占比 ≥0.50 或平均 Write <0.50 标为策略崩塌。

| run | 正常 | 策略崩塌 | 设施故障 | 无法判断 |
|---|---:|---:|---:|---:|
| formal-h2 | 15 | 10 | 0 | 2 |
| klfix-h2 | 15 | 16 | 0 | 4 |
| knee05 | 15 | 39 | 9 | 5 |

主分析 formal-h2：第 1–15 步为正常，第 16–25 步为策略崩塌。第 16 步起零 Write 占比升到 0.672，平均 Write 降到 0.54，设施会话占比为 0。第 19 步抽查可见大量会话 `produced no kernel_code.py`。第 26 步零 Write 占比 0.453，落在正常与崩塌之间，标为无法判断。第 27 步只有 15 个对不上题单的 session，标为无法判断。第 10、20 步各有 731 个对不上训练/验证题单的 session，分类表中单列，后期趋势只应在标为正常的步上计算。

klfix-h2 缺第 2–10 步，单独报告。knee05 第 16–25 步大量 `sandbox failed to start`，Docker daemon 不可连，标为设施故障；第 38 步之后转为策略崩塌。零 Write 抽查 5 条：后期会话常见只 Read 或不调用工具。

### Q3 题源检查重跑

第二轮原报告已另存为 `reports/Q3_source_check_r1.md`。同一批冻结 30 题，种子 `20261224`，题单未改。

修正内容：缩放同时改写 `get_inputs()` 字面量、联动的 `get_init_inputs()`、模块级与局部 shape 常量、元组赋值；不改 `randint` 取值范围和 `dim=`；每题至少 2 个缩放点，其中一个最后一维不是 2 的幂。重合检查拆成精确重合、holdout_family 族级重合、观察题重合。生产评测合并 formal-h2、klfix-h2、knee05。

首行结论：**部分可用**。详见 `reports/Q3_source_check.md`。

| 项 | 值 |
|---|---|
| 可参数化 | 30/30，比例 1.000，95% 区间 [0.886, 1.000] |
| 可用 | 27/30，比例 0.900，95% 区间 [0.744, 0.965] |
| CPU 原 shape | 30/30 |
| 缩放检查通过 | 29/30 |
| 评测池精确重合 | 0 |
| holdout_family 族级重合 | 2：`log_exp_Conv1d`（conv）、`ReLU_MaxPool2d`（pool） |
| 观察题重合 | 0 |
| 与 27 道训练题重合 | 0，单列不进入结论 |

不可用 3 题：`relu_GLU` 在最后一维非 2 的幂时因 GLU 要求偶数维失败；另外两题因 holdout_family 族级重合不可用。CPU 上只执行了可信参考，未执行候选代码。

## 6. 单测

```bash
python3 -m pytest -q tests/experiments/test_reconstruct_versions.py \
  tests/experiments/test_q1b_prepare.py tests/experiments/test_score_edits.py \
  tests/experiments/test_measure_edits.py tests/experiments/test_q3_and_audit.py
```

42 通过。其中重建 9、合同/导出/泄漏/parquet 7、评分 14、假后端测量 7、Q3/审计/分类 5。

## 7. 仍阻塞 B 段的事项

1. B 段授权表仍空。未填写前不启动 B1/B2/B3，不选卡，不停别人的进程。
2. 提交树仍无 `artifact_export_dir`、`V4_EXPORT_PER_EPISODE`、`V4_STOP_BEFORE_UPDATE`、`V4_ADVANTAGE_DUMP`。这些补丁仍只在工作树。未进入提交树前不能启动 Q1b。
3. Q1b 仍需两批。27 题子集父子都能编译的修改仍是第二轮的 86 条，低于 150 条门槛。
4. GO-A 新口径要等 B 段测出 \(u^{(1)}\ne0\) 的修改后才能计数。A 段没有 \(u^*\)。
5. cudaLLM 题源为部分可用。是否纳入后续训练题，以及 Q6 是否从原始 Qwen3.8-27B 起步，由负责人决定。
6. 隐藏 shape 表对种子不敏感。若负责人要求隐藏尺寸本身随 `20261225` 重抽，需要另定规则后再生成。

本轮到此停止。
