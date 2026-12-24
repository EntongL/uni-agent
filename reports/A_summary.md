# V5 A 段摘要｜生产 27B RL 轨迹已定位，题单不符后停止

**状态：A 段未完成，停在第 12 节第 4 步的轨迹确认。** 本轮未占 NPU，未执行候选代码，未停任何现有进程，未启动 B 段，未解码 `trajectory.npz`，未重建 Q1 版本台账。V4 仍为 `HOLD_REFERENCE`，原 `gate.json` SHA-256 仍为 `b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300`。

按负责人 2026-12-24 指示，只读核对了 `/mnt/model/linkst/ascend-rl/uni-agent/var/runs`。该目录下存在带权更新的 Qwen3.8-27B RL run。训练数据是 cudaLLM / cudaLLM-sow，与 v5 冻结的 27 道 AscendKernelBench 可用题交集为 0。按第 12 节第 12 条，记录差异后停在当前步骤，不改门槛、题单或口径。Q0 离线统计、Q1 版本重建、27 题合同生成、Q1b dry-run 和 Q2 脚本均未开始。

## 1. 仓库与运行环境

| 项 | 实测 |
|---|---|
| 主机 | `atlas-42` |
| 分支 / commit | `dsl_demo` / `828c23fa01f6e5ca7518e481568349ced66c7a40`（`update v5 plan`） |
| verl 子模块 | `7de6697d139aac7c6c626fb3d94ddd4433fca985-dirty` |
| 未提交改动 | `uni_agent/tasks/triton_op_generator/task.py`；`verl/verl/trainer/ppo/v1/trainer_base.py`；未跟踪 `tests/experiments/test_s_prospective.py`、`reports/`、`experiments/edit_credit/` |
| NPU | 本轮未重新占用，也未停常驻进程 |
| 本轮卡时 | 0 |

工作树相对已提交代码的 SHA-256（与 2026-12-23 核对一致，本轮未改这些文件）：

| 文件 | 已提交 | 工作树 |
|---|---|---|
| `uni_agent/tasks/triton_op_generator/task.py` | `ac5990efc528e155c354f1419810d41745791bed53ca2280fbdf7d08f6df3402` | `f4cf499fa45d425659a6de4438488e4a707d0ce477bc8a1e558c93d694a94f41` |
| `verl/verl/trainer/ppo/v1/trainer_base.py` | `e2ca9b9af567fbd0c99224475fafec7c881bc3e3ff730fdc6e8825c844b34e58` | `f15ba780d29a673f632688c2c6465af95a760a2565734d805655d1112f84d3d4` |
| `tests/experiments/test_s_prospective.py` | 不在仓库中 | `dfa1ff12ad2b43348dd3c1b9769a5f70bf2fd1dba03e492cd50b93976a2a5a24` |

本轮没有提交这些补丁。

## 2. 生产 27B RL 轨迹

**结论：生产 27B RL 轨迹在 atlas-42 可读。** 根目录是 `/mnt/model/linkst/ascend-rl/uni-agent/var/runs`（属主 `HwHiAiUser`）。其中 12 个目录名以 `qwen38-27b` 开头，`train.yaml` 的模型路径均为 `/assets/checkpoints/Qwen3.8-27B`，项目名均为 `UniAgent-Qwen3.8-27B`。同根下还有更早的 27B cudaLLM run。这些都不是 `${RAY_DATA_HOME}/input/logs/<PROJECT>/<EXP>/` 布局。

未用 4B smoke 或冻结 27B P1/P2 冒充这批生产轨迹。冻结 P1/P2 仍单独列在第 2.5 节。

### 2.1 实际目录布局

每个 run 大致为：

```text
/mnt/model/linkst/ascend-rl/uni-agent/var/runs/<run_id>/
  train.yaml  task.yaml  launch-plan.json
  agents/step_<N>/session-.../{trajectory.json,trajectory.npz,framework.log,task.log}
  episodes/<episode_id>/
  checkpoints/global_step_*
```

容器内对应路径是 `/workspace/var/runs/<run_id>/...`。`formal-h2` 的 `launch-plan.json` 写明两节点：atlas-41 head（`10.1.50.81`）、atlas-42 worker（`10.1.50.83`），常驻容器 `ascend-triton-resident`，工程目录 `/mnt/model/linkst/ascend-rl/uni-agent`。

抽样 `trajectory.json` 只有 `reward_score`、`num_turns`、`reward_metrics` 等摘要。同目录 `trajectory.npz` 含 `traj0_prompt_ids` / `traj0_response_ids`。工具调用原文需按计划用 tokenizer 解码 npz，本轮未解码。

这些 run 的 `task.yaml` 均为 `cleanup_episode: false`、`retain_failed_episode: true`，因此成功 episode 仍保留在 run 目录，而不是计划第 5.1 节第 3 项的 `/tmp/uni-agent-triton-episodes/`。`max_turns` 为 20，计划第 5.1 节写的当前配置是 `max_turns: 12`。

### 2.2 `qwen38-27b*` 盘点

12 个 run 合计：session 37433，可读 `trajectory.json`/`trajectory.npz` 各 26863，episode 27808。

| run | 训练步 | session | 可读轨迹 json/npz | episode | 唯一算子 | checkpoint |
|---|---|---:|---:|---:|---:|---|
| `qwen38-27b-cudallm-formal-h2` | 1–27，无缺步 | 5852 | 5698 / 5698 | 5838 | 1327 | `global_step_10`，`latest=10` |
| `qwen38-27b-cudallm-klfix-h2` | 1 与 11–44；缺 2–10 | 4945 | 4870 / 4870 | 4959 | 719 | `global_step_10` 与 12–44 偶数步；`latest=42` |
| `qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800` | 15–88；缺 32/42/52/62/72/82 | 25740 | 15784 / 15784 | 16115 | 1373 | 符号链接指向不存在的 `/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261207T2103+0800/checkpoints` |
| `...sow-onpolicy-20261215_232158` | 仅 step_1 | 128 | 127 / 127 | 128 | 16 | 无 |
| `...sow-onpolicy-20261216_023017` | 仅 step_1 | 128 | 128 / 128 | 128 | 16 | 无 |
| `...sow-onpolicy-20261216_140927` | step_1–2 | 256 | 256 / 256 | 256 | 32 | 无 |
| `...sow-onpolicy-20261216_093214` | 仅 step_1 | 128 | 0 / 0 | 128 | 16 | 无 |
| `...sow-onpolicy-20261216_110733` | 仅 step_1 | 128 | 0 / 0 | 128 | 16 | 无 |
| `...sow-onpolicy-20261216_130028` | 仅 step_1 | 128 | 0 / 0 | 128 | 16 | 无 |
| `...sow-onpolicy-20261216_022220` | 无 agents | 0 | 0 / 0 | 0 | 0 | 无 |
| `...sow-onpolicy-20261216_084352` | 无 agents | 0 | 0 / 0 | 0 | 0 | 无 |
| `...sow-onpolicy-20261216_100316` | 无 agents | 0 | 0 / 0 | 0 | 0 | 无 |

步间没有整目录清空：`formal-h2` 的 step_1 到 step_26 都保留了 session 与轨迹；step_27 有 15 个 session，轨迹数为 0。缺轨迹的 session 通常只剩 `framework.log` 与 `task.log`。`formal-h2` 的 `step_10`/`step_20` 各约 1020 个 session，高于常见的 128，按原样计数，未合并或丢弃。

`formal-h2` 抽样 400 个 episode：390 个有 `output/kernel_code.py`，379 个有 `output/agent-eval/attempt-*.json`，360 个有 `final-eval/result.json`，73 个有 `final-eval/kernel-attempt-*.py`。完整分母未做全量扫描。

### 2.3 训练题单与 27 题交集

| run 组 | `train_files` | episode 名前缀 | 与 27 题交集 |
|---|---|---|---|
| formal-h2 / klfix-h2 / knee05 | `/assets/uni-agent/var/datasets/benchmark-cudaLLM-full-split-20261124/train.parquet` | `cudallm_level*` | 0 |
| 上述 sow-onpolicy | `/assets/uni-agent/var/datasets/cudaLLM-sow/level1+2.parquet` | `cudallm-sow_level*` | 0 |

主机对应数据在 `/mnt/model/linkst/ascend-rl/uni-agent/var/datasets/`。cudaLLM 训练集 parquet 8028 行，`instance_id` 形如 `cudallm/level1/ConstantPad1d`。12 个 `qwen38-27b*` run 的 episode 中，`kernelbench_*` 目录数为 0。按 27 题文件名主干做严格匹配，交集也为 0。名称里出现 `relu`、`Sigmoid`、`Tanh` 的，是 cudaLLM 复合算子，例如 `cudallm_level2_relu_GroupNorm`、`cudallm-sow_level1_04114_Sigmoid_bitwise_xor`，不是 `level1/2_ReLU.py` 或 `level1/4_Sigmoid.py`。

`formal-h2` 另有 2 个非标准 episode 目录：`11000157504582401792`、`softmax_kernel_fuse_432952`。

计划第 5.1 节要求 Q1 各项再按“是否属于 27 道可用题”分列，Q1b 规模也只在 27 题子集上判断。这批生产 27B RL 在 27 题子集上的历史修改数为 0，不能据此宣布“历史数据够用”。本轮未改 27 题名单。

### 2.4 同根下其他 27B run

同根下还有更早的 Qwen3.8-27B run，训练文件同样是 cudaLLM 系列。只登记，不并入 Q1 分母：

| run | 训练文件 | session | 可读轨迹 | episode | 备注 |
|---|---|---:|---:|---:|---|
| `uniagent-formal-3node-2plus1-20251125-r2` | cudaLLM full-split train | 320 | 319 | 321 | 全是 `cudallm_*` |
| `uniagent-cyf-formal-3node-2plus1-r5` | 同上 | 371 | 354 | 372 | 全是 `cudallm_*` |
| `cyf-formal-30step-20261126T0050Z` | 同上 | 293 | 275 | 294 | 全是 `cudallm_*` |
| `cudallm-4node-30step-20261124-run8` | 同上 | 154 | 119 | 155 | 全是 `cudallm_*` |
| `sow-onpolicy-sync-n42-r3` | cudaLLM-sow | 79 | 47 | 54 | 全是 `cudallm-sow_*` |
| `segment-grpo-l1-20261116T165602Z` | `cudallm-30-seed42-20261116/level1/train.parquet`；val 为 `kernelbench50-20261113/validation.parquet` | 24 | 24 | 24 | 20 个 cudaLLM + 4 个 kernelbench |
| `segment-cyf-41-45-20261129T165756Z` | cudallm-30 level3 | 290 | 222 | 292 | 全是 `cudallm_*` |

`kernelbench50-20261113/validation.parquet` 只有 2 行：`level1/9_LogSoftmax.py`、`level2/9_RMSNorm_.py`，二者都在 27 题内。带这套 val 的 `segment-grpo-*` 每个 run 只有数个 kernelbench episode，覆盖 2 题，达不到“≥150 条可编译修改、≥18 题、≥3 族”。`kernelbench50` 的 train parquet 有 48 行 AscendKernelBench 题，但上述生产 run 的 `train_files` 没有指向它。

### 2.5 此前在 `/mnt/model/lientong` 找到的轨迹，仍按 run 分开

| 来源 | trajectory.json / npz | 说明 |
|---|---:|---|
| 4B smoke | 4 / 4 | 计划禁止冒充生产 27B |
| 冻结 27B P1 | 8 / 8 | `V4_STOP_BEFORE_UPDATE`，无权重更新 |
| 冻结 27B P2 | 48 / 48 | 同上；AscendKernelBench 题，但是冻结筛查，不是生产 RL |

计划文档中的 `/home/naie/work/input/logs` 在 atlas-42 上仍不存在。atlas-41 的 SSH 本轮未再尝试。生产轨迹已能在 atlas-42 的共享盘路径上读到，因此 41 登录不再是“轨迹是否存在”的阻塞项。

### 2.6 对 Q1 / Q1b 的影响

- 生产 27B RL 轨迹目录已确认存在，且多数主 run 跨多个训练步，步间未整目录清理。
- 这批轨迹的算子是 cudaLLM，27 题子集分母为 0。
- 旧提示是否含动态 shape 约定，需解码后才能逐条核对；即便可用，也只能按第 0 页写成“跨 shape 迁移诊断”，且须与 Q1b 分母分开。
- 在负责人决定是否允许把 cudaLLM 轨迹纳入 Q1、或是否改题单之前，不重建 `q1/versions.jsonl`，不宣布 Q1b 只需第一批或必须两批。

## 3. `artifact_export_dir` 与三个 `V4_*` 开关

与 2026-12-23 核对结果相同。已提交树没有这四项；工作树未提交补丁里有。任务配置基类 `extra="forbid"`。已提交 `task.py` 在带 `artifact_export_dir` 的启动配置上会校验失败。

已提交代码（HEAD `828c23f` / verl `7de6697`）：四项均不存在。

工作树：

- `artifact_export_dir`、`V4_EXPORT_PER_EPISODE`：`uni_agent/tasks/triton_op_generator/task.py` 第 86、109、186–192、487–501 行。
- `V4_STOP_BEFORE_UPDATE`、`V4_ADVANTAGE_DUMP`：`verl/verl/trainer/ppo/v1/trainer_base.py` 第 107–117、655–658、1816 行。
- 启动脚本 `experiments/verification_budget/launch_p2_frozen.sh`、`launch_p1_frozen.sh` 注入这些字段与环境变量。

在补丁提交或重实现并确认“更新前停下”生效之前，不得启动 Q1b。

## 4. 与计划相符、本轮未改动的口径

- 可用题池仍为 **27**。未改题单。
- S 阶段 8 题合同仍在 `experiments/verification_budget/s_prospective/contracts.jsonl`；其余 19 题尚未生成。
- S 前瞻仍为 `HOLD-S`，0 候选，0 卡时。
- 第 0 页 B 段授权表仍为空。

27 题名单：

`level1/6_Swish.py`，`level1/21_Max_reduction_over_a_dimension.py`，`level1/10_FrobeniusNorm_.py`，`level3/4_Gemm_Add_ReLU.py`，`level3/6_Matmul_Dropout_Softmax.py`，`level1/5_Tanh.py`，`level1/24_Min_reduction_over_a_dimension.py`，`level1/28_MSELoss.py`，`level2/9_RMSNorm_.py`，`level1/9_LogSoftmax.py`，`level1/26_cumprod.py`，`level3/3_Gemm_BatchNorm_GELU_ReLU.py`，`level1/1_Matrix_scalar_multiplication.py`，`level1/23_Argmin_over_a_dimension.py`，`level1/29_HuberLoss.py`，`level1/11_L1Norm_.py`，`level1/8_Softmax.py`，`level2/4_Matrix_vector_multiplication_.py`，`level1/4_Sigmoid.py`，`level1/20_Mean_reduction_over_a_dimension.py`，`level2/10_CrossEntropyLoss.py`，`level2/7_BatchNorm.py`，`level2/3_Batched_matrix_multiplication.py`，`level1/2_ReLU.py`，`level1/22_Argmax_over_a_dimension.py`，`level1/12_L2Norm_.py`，`level2/1_Square_matrix_multiplication_.py`。

## 5. 计划与环境差异

1. 计划第 5.1 节写生产日志在 `${RAY_DATA_HOME}/input/logs/<PROJECT_NAME>/<EXP_NAME>/`。实际生产 27B RL 在 `/mnt/model/linkst/ascend-rl/uni-agent/var/runs/<run_id>/{agents,episodes,checkpoints}`。
2. 计划第 5.1 节第 3 项写 episode 在 `/tmp/uni-agent-triton-episodes/`，且 `cleanup_episode: true` 时成功目录会删。这批 run 把 episode 写在 run 目录下，且 `cleanup_episode: false`。
3. 已找到的生产 27B RL 训练题是 cudaLLM / cudaLLM-sow。v5 的 Q1 27 题分列与 Q1b 规模判断针对 27 道 AscendKernelBench 可用题。二者交集为 0。
4. 这批 run 的 `max_turns` 为 20；计划第 5.1 节写当前配置 `max_turns: 12`。
5. `knee05` 的 checkpoints 是失效符号链接；klfix 缺 step 2–10；部分 sow run 有 session/episode 但轨迹数为 0。
6. 已提交树仍无 `artifact_export_dir` 与三个 `V4_*`；工作树有未提交补丁。
7. `tests/experiments/test_s_prospective.py` 仍只在工作树，未被 git 跟踪。
8. 执行节点是 atlas-42，不是文档中的 `/home/naie/work` 训练 notebook 布局。

## 6. Q1 分母、产出率、卡时

以下各项本轮均未计算。生产轨迹已定位，但 27 题子集为空，且版本重建尚未开始：

- 版本数分布、可编译修改数、修复型 / 优化型
- 首次在 \(s_0\) 上通过的版本数
- 每会话平均修改数与首次通过数
- 27 题子集上的上述分列
- Q1b 是否只需第一批

卡时估算仍只引用计划原文：B2 第一批约 111 卡时，第二批约 284 卡时。B 段授权表未填，本轮不申请、不占用。

## 7. 已运行命令

```bash
# 只读盘点负责人给出的路径
ls /mnt/model/linkst/ascend-rl/uni-agent/var/runs
# 对 qwen38-27b* 及其他 run 统计 agents/step_*/session-*、
# trajectory.json/npz、episodes、checkpoints、train.yaml/task.yaml
# 核对 episode 名与 27 题交集
# 读取 kernelbench50 / cudaLLM parquet 的 extra_info
sha256sum /mnt/model/lientong/v4_runs/v4_p2audit_20261218T090130Z_0a33571/p2/gate.json
git rev-parse HEAD
git status --short
```

未运行 pytest，未运行候选，未加载模型，未解码 npz，未 SSH 到 atlas-41。

## 8. 待负责人决定

1. 生产 27B RL 已定位为 cudaLLM 题单。是否允许 Q1 在 cudaLLM 轨迹上做版本台账，并继续把 27 题子集单独列为 0；还是另有 AscendKernelBench 27 题上的 27B RL 目录。在决定前不改题单，也不把 cudaLLM 分母写成 27 题结果。
2. 是否提交当前未入库补丁：`task.py` 的 `artifact_export_dir` 与 `V4_EXPORT_PER_EPISODE`，verl `trainer_base.py` 的 `V4_STOP_BEFORE_UPDATE` / `V4_ADVANTAGE_DUMP`，以及 `tests/experiments/test_s_prospective.py`。
3. 确认上述差异后，是否继续 A 段剩余工作：Q0 第 1、4 项，Q1 重建，27 题合同，Q1b dry-run，Q2 合成数据单测。
4. B 段授权表仍空。未填写前不启动 B1/B2/B3。

本轮到此停止。
