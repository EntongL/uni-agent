# V5 A 段第二轮摘要｜Q1 台账完成，Q1b 需两批，cudaLLM 题源部分可用

**状态：A 段本轮任务已做完，停在第 12 节第 7 步。** 未占 NPU，未执行候选代码，未加载模型权重，未启动 B 段，未提交。第一轮 `experiments/edit_credit/reports/A_summary.md` 未改。V4 仍为 `HOLD_REFERENCE`，原 `gate.json` SHA-256 仍为 `b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300`。

按负责人 2026-12-24 指示，执行入口第 8 条与第 12 节：Q0、Q1（cudaLLM 单列一层）、27 题合同与 Q1b dry-run、Q2 脚本单测、cudaLLM 题源检查。

## 1. 仓库与环境

| 项 | 实测 |
|---|---|
| 分支 / commit | `dsl_demo` / `09a1a77b210ff91545da320ffed2afa3493d7e2e`（`update v5 plan`） |
| verl 子模块 | `7de6697d139aac7c6c626fb3d94ddd4433fca985-dirty` |
| 未提交补丁 | `task.py` `f4cf499f…`；verl `trainer_base.py` `f15ba780…`；未跟踪 `test_s_prospective.py` `dfa1ff12…` |
| tokenizer | `/mnt/model/models/Qwen3.8-27B`；`train.yaml` 中的 `/assets/checkpoints/Qwen3.8-27B` 本机未挂载 |
| NPU / 卡时 | 0 |
| 候选代码 | 未执行。合同与题源检查只在 CPU 上跑了可信参考 |

本轮没有修改、也没有提交 `task.py`、verl `trainer_base.py`、`test_s_prospective.py`。Q1b dry-run 在当前工作树上解析配置，**依赖未提交补丁**。Q1b 启动前须确认这些补丁已进入提交树。

仓库根目录 `reports/A_summary.md` 与第一轮摘要重复。计划要求 `git rm`，本轮按“不提交”未执行删除。

## 2. Q0

详见 `reports/P2_close.md`。补验目录 `/mnt/model/lientong/v4_runs/v4_p2close_20261224T030920Z_09a1a77`。

仅数值口径与核对值一致：符号不一致 14（10/2/2），错误正优势 5，噪声放大 3。含 decoy：符号不一致 10（7/2/1）。严格复用可判 0，宽松复用可判 17，两种口径都是 `HOLD_REFERENCE`。B 段崩溃归因与 Batched matmul 复测未跑。

## 3. Q1 分母（按层，不合计）

tokenizer 哈希：`tokenizer.json` `0997f410…`，`tokenizer_config.json` `b11349aa…`，`vocab.json` `ce99b4cb…`，`merges.txt` `a9d356d7…`。

试跑：formal-h2 step 1，种子 `20261224`，20 个 session。episode 对齐 20/20，终稿哈希 20/20。`kernel-attempt` 13 份中 11 份命中重建版本。

### 冻结 27B / 27 题子集

| 项 | 值 |
|---|---:|
| session / 可读 / 解码 / episode 对齐 | 54 / 54 / 54 / 54 |
| 版本 | 166 |
| 版本数分布 1 / 2 / 3 / ≥4 | 20 / 9 / 6 / 19 |
| 非同哈希修改 | 104 |
| 父子都编译 | 86（修复 12，优化 5，其他 69） |
| 首次通过 | 32（首版 21，后来修复 11） |
| 每会话修改 / 首次通过 | 1.926 / 0.593 |
| 覆盖题 / 族 | 26 / 6 |
| 终稿哈希一致 | 49 |

父子都编译修改覆盖 19 题、6 族。冻结层另外 4 个 session 不进 27 题子集：2 个无轨迹，2 个 HingeLoss。`cumprod` 不在冻结 P1/P2 session 中。

### 冻结 27B / 其他

session 4，可读 2，版本 10，父子都编译修改 0。

### cudaLLM / formal-h2 训练

| 项 | 值 |
|---|---:|
| session / 可读 / 解码 | 5530 / 5376 / 5376 |
| episode 对齐 | 4395 |
| 版本 | 11581 |
| 非同哈希修改 / 父子都编译 | 7235 / 6759 |
| 修复 / 优化 / 其他（父子都编译） | 1724 / 662 / 4373 |
| 首次通过 | 2880（首版 1296，后来修复 1584） |
| 每会话修改 / 首次通过 | 1.308 / 0.521 |
| 27 题交集 | 0 |

验证 session 单独列：322 个，每会话修改 1.031，首次通过 0.512。

逐步代理量见 `reports/Q1.md`。训练步早/中/晚的非同哈希修改为 3173 / 3425 / 637。step 16 之后每会话修改和首次通过率明显下降。这些只是已保存判定上的代理量，不写因果结论。

### cudaLLM / klfix-h2 与 knee05

二者单独报告，不与 formal-h2 拼曲线。

- klfix-h2：session 4945，可读 4870，每会话修改 0.641，首次通过 0.349。缺 step 2–10。
- knee05：session 25740，可读 15784，每会话修改 0.747，首次通过 0.254。从 step 15 续跑。

sow-onpolicy、更早 cudaLLM run、`segment-grpo-*`、4B smoke 只登记。

生产 run `max_turns=20`，Q1b 沿用 P2 的 `max_turns=12`。

## 4. 27 题合同与 Q1b dry-run

- 27 题合同：`q1b/contracts.jsonl`。S 阶段 8 题复用，其余 19 题由 `build_prospective_inputs()` 生成。
- 27 题 CPU 参考 12 点全部通过有限值、形状关系和 dtype。
- 参考 `Model` 未改；`get_inputs()` 改为公开示例；diff 在 `q1b/contract_diffs/`。
- 隐藏 11 点未出现在 `q1b/agent_visible/` 的提示和参考中。
- 原提示对照 15 题已按族分层、种子 `20261223` 冻结：`q1b/original_prompt_sample.json`。
- `launch_q1b.sh` dry-run 通过：解析 `max_turns=12`、写入 `artifact_export_dir` 与三个 `V4_*`，未加载模型，未起 Ray。
- 版本导出单测：导出文件与验证次序一致。
- 更新前停下：工作树 `trainer_base.py` 含 `V4_STOP_BEFORE_UPDATE`，dry-run 配置已写入该开关。提交树仍无此开关。

## 5. Q1b 是否需要两批

只看 27 题子集：父子都能编译的修改 **86** 条，覆盖 **19** 题、**6** 族。门槛是 ≥150 条、≥18 题、≥3 族。条数不足，**Q1b 按两批执行**。cudaLLM 层不参与这一判断。

卡时仍按计划原文：第一批约 111 卡时，第二批约 284 卡时。依据是 P2 实测 48 会话 355,200 卡秒，每会话约 2.06 卡时。B 段授权表未填，本轮不申请、不占用。

## 6. Q2 脚本

`measure_edits.py` 与 `score_edits.py` 已落地。A 段只做 dry-run 与合成数据单测，覆盖回退、局部正确、空父版本、噪声带、`s0` unknown、decoy、设备崩溃、`low_blocks`，以及 GO-A、GO-B、HOLD、STOP。未做 A/A 校准，未测历史修改。

## 7. cudaLLM 题源

首行结论：**部分可用**。详见 `reports/Q3_source_check.md`。

种子 `20261224` 分层冻结 30 题。可参数化 26/30，比例 0.867，95% 区间 [0.703, 0.947]。CPU 参考原 shape 30/30 通过，缩放 shape 15/30 通过。与评测池精确重合 0，名称近似重合 18。parquet 无许可字段，`data_source=ascend_triton`。生产 27B 已在该训练集上训练过，Q6 若使用须从原始 Qwen3.8-27B 起步并披露。

## 8. 已运行命令与测试

```bash
git pull --ff-only
python3 -m experiments.edit_credit.p2_close
python3 -m pytest -q tests/experiments/test_reconstruct_versions.py
python3 -m experiments.edit_credit.reconstruct_versions --trial-only
python3 -m experiments.edit_credit.reconstruct_versions
python3 -m experiments.edit_credit.q1b_prepare
DRY_RUN=1 bash experiments/edit_credit/launch_q1b.sh
python3 -m experiments.edit_credit.measure_edits
python3 -m experiments.edit_credit.q3_source_check
python3 -m pytest -q tests/experiments/test_reconstruct_versions.py tests/experiments/test_q1b_prepare.py tests/experiments/test_score_edits.py
```

pytest：重建 9、合同/导出 4、Q2 评分 12，合计 25 通过。

## 9. 待负责人决定

1. 是否提交 `task.py` 的 `artifact_export_dir` / `V4_EXPORT_PER_EPISODE`、verl `trainer_base.py` 的 `V4_STOP_BEFORE_UPDATE` / `V4_ADVANTAGE_DUMP`，以及 `tests/experiments/test_s_prospective.py`。未进入提交树前不能启动 Q1b。
2. 是否按两批执行 Q1b，并填写 B 段授权表。
3. cudaLLM 题源为部分可用。是否在去重近似重合、补合同之后把它纳入后续训练题。
4. 是否删除仓库根目录重复的 `reports/A_summary.md`。
5. B1/B2/B3 授权表仍空。未填写前不启动 B 段。

本轮到此停止。
