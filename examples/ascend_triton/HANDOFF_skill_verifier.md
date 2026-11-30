# Ascend Triton Skill Verifier 交接笔记

日期：2026-11-13  
分支 / 代码：`/SharePath/lientong/codes/uni_agent_br_ascend_triton`（`ascend_triton`）  
旧 KernelGYM 仓：`/home/naie/work/lib/py/uni-agent`（不要混用）

目标：不用 KernelGYM 打分，也不靠裸 prompt 直接生成；Claude 在 `agent_workdir` 里跟 skill 写算子，最终用 verifier skill 的 `verify.py` / `benchmark.py` 出 reward。Docker 用常驻 `uni-agent-resident`，reward 单独重做。

---

## 1. 已做修改（SharePath 代码）

### Task / reward
- `uni_agent/tasks/triton_op_generator/task.py`
  - 最终打分走 `verifier_client` + `score_verifier_result`（不再调 KernelGYM）
  - `use_agent_skills=true` 时 workdir 跑 Claude，跟 CLAUDE.md / skills
  - 新增 `verifier_python`（独立 venv 解释器）
- `uni_agent/tasks/triton_op_generator/verifier_client.py`
  - 去掉 `verify.py` 不认识的 `--dsl/--backend/--framework`
  - 按 skill 约定：`freeze_baseline` → `{work_dir}/{op}.py` + `output/final/verify/` → `verify.py` / `benchmark.py`
- `uni_agent/tasks/triton_op_generator/reward.py`
  - 保留 `score_verifier_result`（正确 0.7 + speedup≤0.3；仅编译 0.3；未编译 0.1）
  - `score_kernelgym_result` 仍在，旧路径兼容，热路径不用

### Recipe 配置
- `examples/ascend_triton/task_config_claude_code.yaml`
  - `agent_workdir`: `/mnt/model/lientong/triton-op-generator`（**不要**再用 `AscendKernelBench/agent`，那是 KernelGYM 裁剪版，无 `verify.py`）
  - `skills_dir`: `.../triton-op-generator/.claude/skills`
  - `verifier_python`: `/mnt/model/lientong/venvs/uni-agent-skill-triton/bin/python`
  - agent `PATH` / `VIRTUAL_ENV` 指向该 venv（agent 里跑的 `python3 verify.py` 也用好 Triton）
  - `kernelgym_*` 字段还在，但 skill 打分路径不用

### 单元测试
```bash
cd /SharePath/lientong/codes/uni_agent_br_ascend_triton
PYTHONPATH=. pytest -q tests/uni_agent/tasks/test_triton_op_generator_*.py -m cpu
# 期望：20 passed
```

---

## 2. 环境侧（resident 容器）

### 独立 Triton venv（不动系统 site-packages）
- 路径：`/mnt/model/lientong/venvs/uni-agent-skill-triton`
- `--system-site-packages` 复用系统 `torch` / `torch_npu`
- Triton 从可用容器 `ascend-rl-uniagent-27b-resident-2841-20261110` 拷入（挂载上的 `triton_ascend-3.6.0-*.whl` **损坏/不完整**，不能 pip 装）
- 系统 `/usr/local/python3.11.15/.../triton`（394M 坏包）**未改** → KernelGYM 旧任务不受影响

冒烟（skill verifier，应过）：
```bash
# 在 uni-agent-resident 内，用 venv python 跑 verifier_client + 小 kernel
# compile_ok=true, correctness_ok=true
```

冒烟（旧 KernelGYM，系统 python3）：
```bash
# AscendKernelBench eval_kernelgym.py --toolkit sandbox_v3
# status=completed, compiled=True, correctness=True
```

### Claude project settings（必须注意）
`triton-op-generator/.claude/settings.json` / `settings.local.json` 曾把 `ANTHROPIC_BASE_URL` 写死成 `127.0.0.1:3456`（或阿里云），**覆盖** uni-agent 注入的 Gateway 隧道 → `Connection refused`。

已处理：
- 备份：`settings*.json.bak-uniagent-20261113034338`
- 去掉了 `ANTHROPIC_BASE_URL` / `ANTHROPIC_*_MODEL` / `CLAUDE_CODE_MAX_*` 等会覆盖训练注入的项
- 若别人恢复了 settings，训练前再检查一次，否则 Claude 又连错 endpoint

---

## 3. 4B 多步试跑结果

### 3a. v2（24k，已结束）

| 项 | 值 |
|----|-----|
| Exp | `20261113_sharepath_skill_4b_multistep_v2` |
| 日志 | `/home/naie/work/input/logs/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/20261113_sharepath_skill_4b_multistep_v2` |
| step_1 reward | 两个 rollout **0.0**（无 `kernel_code.py`） |
| 根因 | `effectiveWindow=24064` → `autocompact blocked` |

### 3b. ctx40k（已停）

| 项 | 值 |
|----|-----|
| Exp | `20261113170625_skill_4b_ctx40k` |
| 配置 | `36864+4096` |
| 结果 | thrashing，reward 0；**未调用** `tool=Skill` |

### 3c. ctx64k（进行中，明显好转）

| 项 | 值 |
|----|-----|
| Exp | `20261113182128_skill_4b_ctx64k` |
| Job | `raysubmit_UqFas5X2jchPuxap` |
| 配置 | `61440+4096=65536`；YAML `CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536` |
| 日志 | `/home/naie/work/input/logs/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/20261113182128_skill_4b_ctx64k` |
| Claude debug | `/tmp/uni-agent-claude-debug.log` |
| Window | `effectiveWindow=61440`（ok→warn，偶发 compact，**未 thrash/blocked**） |
| Skill 工具 | **已调用**：`triton-task-extractor` → `triton-op-designer` → `triton-op-coding` |
| 产物 | episode 下已有 `op_matrix_scalar_mult_*/{model,matrix_scalar_mult,precheck,sketch,baseline}`；尚待 `OUTPUT_DIR/kernel_code.py` + verifier + reward |

过程日志怎么看 skill：

```bash
# 1) task 侧：是否 thrash / 有无 kernel / reward
grep -Rh 'Autocompact\|run_task done\|no kernel\|Skill' \
  /home/naie/work/input/logs/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/<EXP> --include='task.log'

# 2) Claude debug：是否加载 skill、是否调用 Skill 工具
/home/naie/.local/bin/docker exec uni-agent-resident sh -lc '
  grep -E "Loaded .* skills|Skill listing over budget|tool_dispatch_start tool=" \
    /tmp/uni-agent-claude-debug.log | tail -n 80
  grep -c "tool=Skill" /tmp/uni-agent-claude-debug.log
'

# 3) framework 轨迹 token
cat .../step_1/session-*/framework.log
```

启动前若 `ray job submit` 报 `/tmp/ray/.../logs` 不存在或 disk full：先 `ray stop -f`，再让脚本重建 head（旧 session 目录曾被删导致 500）。

---

## 4. 下一步建议（按优先级）

1. **40k 仍 thrash → 继续放大或减开销（二选一或并行）**
   - 试 `MAX_PROMPT_LENGTH=57344` + `MAX_RESPONSE_LENGTH=8192`（约 64k），YAML `CLAUDE_CODE_MAX_CONTEXT_TOKENS` 对齐；注意 4B BSHD OOM 风险
   - **更稳**：训练态只挂 `triton-op-coding` / `triton-op-verifier`（少挂 designer/optimizer 等），提高 `skillListingBudgetFraction`，砍短 `CLAUDE.md`；`CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS` 再降（大文件 Read 是 thrash 主因之一）
2. **确认 Skill 真正被调用**：debug 里应出现 `tool_dispatch_start tool=Skill`；现在只有 Read/Bash，说明模型没走 Skill 工具（可能因 listing 截断 + thrash 太早退出）
3. **验收标准** 不变：非零分层 reward + skill verifier `result.json` + ckpt
4. **双仓隔离** 不变；系统 Triton 别动
5. **磁盘**：根 overlay 仅 ~1G 空闲；`/tmp/ray` 涨满会再次弄挂 Ray，跑完或中途可清旧 session logs

---

## 5. 常用命令

```bash
source /home/naie/work/lib/py/venv/bin/activate
cd /SharePath/lientong/codes/uni_agent_br_ascend_triton
export DEVICE=npu VERL_PLATFORM=huawei
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
unset LOCAL_RANK

# 多步 4B（默认 3 step；可覆盖 EXP_NAME / TOTAL_TRAINING_STEPS / 长度）
TOTAL_TRAINING_STEPS=3 \
EXP_NAME="$(date +%Y%m%d%H%M%S)_skill_4b" \
bash examples/ascend_triton/train_megatron_4b_multistep.sh

# 看 reward
grep -Rh 'run_task done' \
  /home/naie/work/input/logs/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/<EXP>/ \
  --include='task.log'

# resident 里看 Claude
/home/naie/.local/bin/docker exec uni-agent-resident \
  sh -lc 'tail -n 100 /tmp/uni-agent-claude-debug.log'
```

---

## 6. 路径速查

| 用途 | 路径 |
|------|------|
| 新代码 | `/SharePath/lientong/codes/uni_agent_br_ascend_triton` |
| 旧 KernelGYM 代码 | `/home/naie/work/lib/py/uni-agent` |
| Skill agent 根 | `/mnt/model/lientong/triton-op-generator` |
| Skill verify 脚本 | `.../.claude/skills/triton-op-verifier/scripts/{verify,benchmark,freeze_baseline}.py` |
| Skill Triton venv | `/mnt/model/lientong/venvs/uni-agent-skill-triton` |
| Resident | `uni-agent-resident` @ `10.1.30.41`（host network + SSH reverse tunnel） |
| 4B 模型 | `/home/naie/work/model/Qwen3.5-4B` |
| Smoke 数据 | `/home/naie/work/input/input/data/uni_agent/ascend_triton_rl_smoke_20261009152557/train.parquet` |
