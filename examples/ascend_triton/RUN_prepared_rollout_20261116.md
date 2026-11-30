# Prepared rollout 试跑记录

日期：2026-11-16  
代码：`/SharePath/lientong/codes/uni_agent_br_ascend_triton`  
配置：`examples/ascend_triton/task_config_claude_code.yaml`（`prepared_rollout: true`）  
启动：`TOTAL_TRAINING_STEPS=1`，其余沿用 `train_megatron_4b_multistep.sh`（64k 上下文，2 个 rollout）

## 启动前状态

- Ray head 已在，16 NPU 空闲，`uni-agent-resident` 在运行。
- 上一次 64k 任务 `raysubmit_UqFas5X2jchPuxap` 状态是 FAILED。rollout 打分之后，actor 更新在 `mul_reduce` 上报了 NPU OOM（尝试分配 972 MiB，设备只剩约 914 MiB）。
- 根 overlay 已满（10G，可用 0）。`/tmp/ray` 约 1.3G。训练日志写在 `/home/naie/work`，那块盘还有空间。

## 报错与处理

### 1. Ray 把 124G 的上传包装进了代码目录

`ray job submit` 在打包 `working_dir` 时，根 overlay（`/tmp`）已经没有空间。临时 zip 落到了仓库里的 `tmpzf1hegtj/_ray_pkg_*.zip`，下一次打包又把这个 zip 自己打进去，文件涨到 124G，任务没有提交成功。

处理：停掉两次提交进程，删掉这个临时包。`runtime_env_npu_smoke.yaml` 排除 `tmp*/` 和 `*_ray_pkg_*.zip`。训练脚本在 `RAY_DATA_HOME/tmp`（这块盘还有约 696G）上设置 `TMPDIR`，再重新提交。

### 2. Job driver 日志写不进 `/tmp/ray`

第二次提交打包成功，但 dashboard 返回 500：

`OSError: [Errno 28] No space left on device: /tmp/ray/session_2026-11-13_17-06-05_409060_3997098/logs/job-driver-raysubmit_qMLKkYxq4gSVNKaC.log`

任务停在 PENDING。现有 Ray head 的 session 在已经写满的 overlay 上。

处理：`ray stop -f` 停掉这个 head。`ray start` 增加 `--temp-dir ${TMPDIR}/ray`，让新 session 写到大盘，然后重新提交。停掉旧 session 后 `/tmp` 空出约 1.3G。

新任务：

- Exp：`20261116102609_prepared_4b`
- Job：`raysubmit_NgAWbvLCrr3hN9Lq`，状态 SUCCEEDED
- 日志：`/home/naie/work/input/logs/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/20261116102609_prepared_4b`
- Driver：`/home/naie/work/tmp/ray/session_latest/logs/job-driver-raysubmit_NgAWbvLCrr3hN9Lq.log`
- Checkpoint：`/home/naie/work/input/ckpts/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/20261116102609_prepared_4b/global_step_1/actor`

### 3. 两个训练 rollout 都写出了 kernel，但都没有编译通过

这次没有再出现「评测根本没跑、reward=0」。两条样本都写了 `output/kernel_code.py`，独立 verifier 都跑完，reward 都是 0.1（评测完成、未编译通过）。两条都打到 `--max-turns 24` 后结束。算子内容是模型写出来的，这次没有改打分或修 kernel。

- rollout 0（`f6a878857d864a279066229771ea8979`，10:41:26）：kernel 能启动，但索引和 grid 对不上，并原地写回输入。`compare` 里 `fw_out.flatten().detach().cpu()` 报 `ACL stream synchronize failed, error code:507035`。`compiled=False correctness=False passed=0/1`。NPU Health 仍是 OK。
- rollout 1（`ab0608bd524a4e9294c2046b784ed03c`，10:49:05）：把运行时的 `pid // BLOCK_SIZE` 包进 `tl.constexpr`，`tl.load` 收到 `triton.language.int64`，报 `Unsupported ptr type triton.language.int64 in tl.load`。同样 `reward=0.1 acc=0.0 finished=False`。

验证集另起了一个 session（`729426160af4412faccc351fb22fefc0`），目录已备好，但没有写出 kernel，driver 记录 `Final validation metrics: None`。训练步不等这条验证。

## 结果

1 step，约 18 分 20 秒。actor 更新完成，没有复现上次的 `mul_reduce` OOM（本步 `actor/perf/max_memory_allocated_gb=20.76`）。checkpoint 已保存。

| 项 | 值 |
| --- | --- |
| rollout 0 / 1 reward | 0.1 / 0.1 |
| acc | 0.0 / 0.0 |
| `critic/score/mean`、`critic/rewards/mean` | 0.1 |
| `critic/advantages/mean` | 0（两条 reward 相同，GRPO advantage 为 0） |
| `actor/pg_loss`、`actor/grad_norm` | 0.0 / 0.0 |
| `response_length/mean` | 13222 |
| `training/num_turns/mean` | 49（轨迹切块，不是 Claude 的 24 轮工具上限） |

## 第二次：Ray 临时目录改为 `tmp_no_sync`，轮数上限 64

改动：

- `train_npu_qwen35_megatron_smoke.sh`：`RAY_TEMP_DIR` 固定为 `/home/naie/work/tmp_no_sync/ray_tmp`，`TMPDIR` 和 `ray start --temp-dir` 都用这个目录，不再用 `/tmp/ray`。
- `train_rl_smoke.sh` 的 `ray start` 同样指向这个目录。
- `task_config_claude_code.yaml`：`max_turns` / `MAX_TURNS` 从 24 改为 64，`run_timeout` 改为 7200。`train_megatron_4b_multistep.sh` 的 `SESSION_TIMEOUT_SECONDS` 默认改为 7200，避免 64 轮被 3600 秒会话超时掐掉。
- 旧 head 的 session 在 `/home/naie/work/tmp/ray`。先 `ray stop -f`，再由脚本在新目录拉起 head。

任务：

- Exp：`20261116111000_prepared_4b_t64`
- Job：`raysubmit_inRU5CD2BPLQP84R`
- 启动日志：`/home/naie/work/input/logs/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/launch_20261116111000_prepared_4b_t64.log`
- Ray session：`/home/naie/work/tmp_no_sync/ray_tmp/session_2026-11-16_11-10-44_826294_2652574`
- 容器里的 Claude 进程参数是 `--max-turns 64`。Raylet 的 `--temp-dir` 是 `/home/naie/work/tmp_no_sync/ray_tmp`。

### 4. 两条 rollout 打分之后，actor 更新 OOM，任务失败

两条训练 rollout 都写出了 `kernel_code.py`，独立 verifier 都跑完，reward 都是 0.1。两条都打满 64 轮。算子错误是模型写出来的，没有改打分。

- rollout 0（`30fd83e44b4f4b988bacba35573f395a`，11:35:42）：`tl.load` 收到 `triton.language.int64`。`compiled=False passed=0/1`，`reward=0.1 acc=0.0 finished=False`。
- rollout 1（`7af6bd4db9a044cd981e102325792174`，12:12:26）：kernel 里 `tl.constexpr(N)` 的 `N` 未定义，`NameError`。同样 `reward=0.1`。

12:15 actor 更新在 `optimizer.step` → `HcclAllreduce` 失败。NPU 14 申请 420478976 字节（约 401 MiB）失败，`ppo_max_token_len_per_gpu=65536`。Job `raysubmit_inRU5CD2BPLQP84R` 状态 FAILED，没有 `step:1` 指标，也没有新 checkpoint。上一轮 24 轮的轨迹更短（`response_length/mean` 13222），同长度配置下 actor 更新能跑完。这次没有把上下文从 64k 改短再重跑，reward 已经打完。

启动日志里的 `cannot import name 'constexpr_function'` 仍是宿主机 venv Triton 3.2.0 的告警，rollout 没有因此停。

## 第二次结果

| 项 | 值 |
| --- | --- |
| Job | `raysubmit_inRU5CD2BPLQP84R`，FAILED |
| rollout 0 / 1 reward | 0.1 / 0.1 |
| acc | 0.0 / 0.0 |
| Claude 轮数 | 两条都是 `Reached max turns (64)` |
| actor 更新 | OOM，未写出本步 checkpoint |
