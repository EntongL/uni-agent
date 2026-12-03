# Ascend Triton 条件化优化实验手册

版本 1.0 · 2026-12-03 · 平台为 Linux + Ascend NPU · 所有命令默认从仓库根目录运行。

**要回答的问题**：给定一段 PyTorch 算子、当前正确的 Triton 实现和有限真机预算，从同一程序分叉、实测一次修改在两种上下文中的效果，能否训练出在新算子上更快找到高性能实现的 LLM？

**第一轮交付**是一张收益散点图、一份覆盖所有失败的结果表，以及是否值得训练模型的决定。按 P0 → P1 → P2 → P3 → P4 执行。P0/P1 只需一张评测卡，可先做。P2 使用新开发集；P3 才用多轮 RL；P4 在冻结的测试集上从 PyTorch 开始生成。各阶段的数字是本计划的起始设计值，未在本机实测。修改预算、阈值、用例或实现时写入新版本，并说明此前看过哪些结果。

## 1. 给执行 AI 的任务入口

> 在 Ascend 机器打开本文件，先执行第 2 节的环境检查和隔离复跑。在现有仓库中实现第 3～5 节要求的最小采集器，只实现到能完成第一轮决定的程度。先跑单个四格实验并核对原始记录，再跑冻结的矩阵和第二次独立会话。输出所有点、失败和未完成项，按第 5 节给出 `go / stop / inconclusive`。已有数据只作探索。达到继续条件才推进下一阶段；资源不足时保留断点和所需预算。不能用估算延迟、历史平均值或 CPU 计时补齐 NPU 测量。

| 阶段 | 输入 | 必须交付 | 主要问题 |
|---|---|---|---|
| P0 复跑 | 历史脚本和当前设备 | 环境、版本、两族正确性与计时记录 | 本机能否得到可信测量？ |
| P1 发现及复测 | 两个算子族、四个等价变体、预定 shapes | 原始逐块记录、失败表、反转图、决定 | 同一次修改能否在不同上下文中稳定反转？ |
| P2 选择预测 | 新增任务与模板、只用训练区建标签 | 留组预测、regret、强简单基线 | 代码上下文是否提供廉价特征解释不了的信息？ |
| P3 训练 | 同一基础模型、训练集、统一真机账本 | 各实验臂 checkpoint、训练曲线、配对消融 | 成组信息是否优于普通快慢配对或更多搜索？ |
| P4 泛化 | 冻结测试集、PyTorch 描述、相同工具 | 逐任务结果、配对区间、成本曲线 | 训练收益能否转移到自由 Triton 代码生成？ |

## 2. P0 · 现有入口与隔离复跑

仓库已有两类源码级实测、CPU FP32 参考、NPU graph 计时和 `triton_op_generator` 训练通路。旧 GEMM 使用固定 tile，旧 RMSNorm 使用固定分块；旧 GEMM 的 B1 有四次 launch。新实验要控制的是两次与一次 launch 的边界，需要新写独立 epilogue。Vector TTIR 组合探针已成功，Cube–Vector 的 TTIR 文本往返曾出现 UB 溢出。主实验统一使用源码 JIT，确保四格的编译路径一致。[历史 GEMM](results/l1_gemm_relu_summary.md) · [历史 RMSNorm](results/l1_rmsnorm_summary.md) · [链接探针](results/link_probe.md)

**可直接运行。** 在已分配评测卡、已激活 Ascend 环境的 Bash 中执行。保留调度器的设备映射；若暴露多张卡，先在作业配置中选定分配给本作业的一张。历史环境可从 `results/env_gemm.json` 对照；版本不同就建立独立实验批次。

```bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PYTHON="${PYTHON:-python3}"
RUN="$(mktemp -d "${PWD}/ascend-interaction-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
export RUN PYTHON
git rev-parse HEAD > "$RUN/commit.txt"
git status --short --untracked-files=no > "$RUN/tracked-status.txt"
git diff --binary HEAD -- experiments/pipelink_ascend > "$RUN/pilot-source.patch"
npu-smi info > "$RUN/npu-before.txt"
"$PYTHON" - <<'PY'
import torch, torch_npu, triton, sys
print(sys.executable, torch.__version__, torch_npu.__version__, triton.__version__)
assert torch.npu.is_available() and torch.npu.device_count() == 1
print(torch.npu.get_device_name(0))
PY
# 两个旧 main 都写脚本所在树的 results/。副本只带代码、配置和文档。
mkdir "$RUN/l1"
tar -C experiments/pipelink_ascend --exclude=results --exclude=__pycache__ -cf - . |
  tar -C "$RUN/l1" -xf -
"$PYTHON" "$RUN/l1/run_l1_gemm_relu.py" 2>&1 | tee "$RUN/p0-gemm.log"
"$PYTHON" "$RUN/l1/run_l1_rmsnorm.py" 2>&1 | tee "$RUN/p0-rms.log"
npu-smi info > "$RUN/npu-after.txt"
echo "$RUN"
```

核对新目录 `l1/results/` 的 JSON 和 summary，逐项检查各组的正确性、正的有限 device latency、原始 replay 样本和设备信息。记录与历史 B2 的差异；若正确性失败、设备共享导致漂移、graph 无法捕获，先解决测量问题。历史表中 GEMM `17×768×1024` 上的微小差异伴随区间重叠，只作为挑选问题的线索。仓库所有旧 `holdout` 均归为已看过的数据。

## 3. P1 · 在一张卡上构造四格干预

**实验单位**为 `算子模板 × shape × 输入契约 × 一组预定义编辑`，简称一个 quartet。四个变体共享数学语义。上下文 `c∈{0,1}` 与编辑选择 `e∈{0,1}` 完全交叉，`T_ce` 表示整段算子的 device latency，单位 µs。`e=0` 是比较起点。每个图都计入完成语义所需的全部 launch。

| 算子族 | 上下文 c=0 / c=1 | e=0 | e=1 | 实现约束 |
|---|---|---|---|---|
| G：GEMM + bias + ReLU | `(BM,BN,BK)=(128,128,64)` / `(64,128,64)` | GEMM 输出 FP32 中间量；一个向量 kernel 完成 bias、ReLU、最终 cast，共两次 launch | 在 GEMM 内完成相同 epilogue，共一次 launch | 两边复用同一 `tl.dot` 主循环、grid 映射与 mask；独立 epilogue 的向量块固定 1024。第二种 tile 要先验证可编译。 |
| R：Residual RMSNorm | 归约块 `BLOCK=1024` / `512` | 一个 program 负责一行，循环累加块内平方和，再遍历一遍写回 | 两个 kernel：先并行写出每行每块的 FP32 部分和，再按行合并、归一化并写回 | 相同 FP32 累加、`eps=1e-6`、最终 FP16 cast；临时数组按 `M × ceil(N/BLOCK)` 分配，尾块补零。这个编辑包括并行归约与中间量开销。 |

实现 G 时复用 `kernels/gemm_relu_b1.py` 的 `gemm_kernel` 和 B2 的融合路径，给两条 wrapper 显式传入相同 tile；旧 `run_l1_gemm_relu.py` 中有固定 tile 的 launch 路径，单改 JSON 不足以实施干预。R 的 e=0 可复用 `kernels/rmsnorm_b2.py`。含 SiLU 的案例另属语义任务。保留每格源码、launch 参数和哈希；同一 kernel 使用不同 constexpr 时，源文件哈希相同是合理的，应再用编译参数和目标区分变体。[GEMM 拆分主体](kernels/gemm_relu_b1.py) · [融合实现](kernels/gemm_relu_b2.py) · [RMSNorm 单核](kernels/rmsnorm_b2.py)

**固定发现矩阵。** G 使用 `configs/l1_gemm_relu.json` 的全部 6 个 main 和 3 个旧 holdout，维度顺序 `(M,N,K)`；R 使用 `configs/l1_rmsnorm.json` 的 9 个 main 和 3 个旧 holdout，顺序 `(M,N)`。共 21 个 quartet、84 个计划格。调通时另选 G `(128,128,128)` 和 R `(4,1024)`，标记 `smoke`；可在这两题上修正实现，冻结源码后重跑 smoke。矩阵启动后若修正算法或更换 tile，保留原版失败记录，在新版本重跑可比四格。

**正确性门槛。** 同一 quartet 内所有格使用相同输入、dtype、layout 和参考；每次新会话使用相同的已冻结正确性输入集。至少 3 个随机种子 `11,29,47`，并覆盖 G 的 `zeros/relu_cutoff/bias_only`，R 的 `zeros/large/small`，含矩阵中非整除的尾块。校验 shape、dtype、有限性及逐元素 `abs(actual-ref) <= atol + rtol*abs(ref)`；沿用先导 G `(0.25,0.05)`、R `(0.004,0.002)` 的绝对/相对容差，另存最大误差、分位数和失败输入。用一个显著错误的变体（如跳过 bias 或去掉归一化）确认测试能检出。新算子在看方法成绩前独立确定容差。语义、容差和参考输入由 evaluator 控制。[G 配置](configs/l1_gemm_relu.json) · [R 配置](configs/l1_rmsnorm.json)

**采集顺序。**

1. 从冻结 manifest 生成全部 quartet、四格、顺序表与种子，先保存再执行。每次会话独立启动进程、重新捕获图。首次和复测建议在不同时间窗、同设备/软件版本运行；复测覆盖全部 21 组，避免只复测看上去有趣的点。
2. 每格先编译、验正确性再捕获，输入、输出及 workspace 在捕获前分配。计时单位是一次完整算子调用；每图捕获 20 次，至少预热 3 次并预回放一次。一次 block 内四格各 replay 一次，使用 NPU event、同步、除以 20。每会话做 12 个 block，可将每 4 个 block 组成一个循环平衡序列，随机置换格名及序列顺序，使各格在每个位置各出现一次。记录实际顺序，避免每个会话都用相同循环。
3. 每个 shape 的每个上下文，另对同一 e=0 实现建两个独立图，以 A/A 同法交错计时。用两图比值的绝对 log 差估计噪声，避免误把计时抖动当成编辑收益。预先指定每族从首次会话所有 A/A 配对 block 汇总的 95 分位为噪声尺度；在查看 A/B 结果前写入阈值文件，第二次会话沿用该阈值。两次都保存 A/A 以检验环境漂移。
4. 单列冷编译、验证、图捕获、设备时间、作业墙时和评测卡占用；每格记录实际 cache 命中或 `unknown`。profiling 如需解释 GM 搬运或资源上限，单独采集，按相同规则各选一个稳定反转、同向、无差异案例（某类为空则跳过）。
5. 固定每格默认编译/验证超时为 300 秒，允许在 smoke 后按本机统一冻结；占卡成本含失败。确定性编译/数值失败直接记录。瞬态服务或设备错误最多重试一次，保留两次尝试；若一格缺失，保留其它格的观测但整组不出反转标签。设备恢复后用新 block 重测受影响的完整配对。

## 4. 给采集器的实现契约

**以下为待实现 CLI 规格。** 先在 `experiments/pipelink_ascend/interaction/` 新增最小入口，可复用 `evaluate.py` 的 graph 计时逻辑，并增加逐 block 随机顺序及实际顺序输出。原函数按固定顺序轮转。下列命令在入口实现且 `--help` 通过后使用。

```bash
P=experiments/pipelink_ascend/interaction/pilot.py
"$PYTHON" "$P" plan --out "$RUN/p1" --seed 1701
"$PYTHON" "$P" smoke --run "$RUN/p1"
"$PYTHON" "$P" measure --run "$RUN/p1" --session discovery --order-seed 1702
"$PYTHON" "$P" measure --run "$RUN/p1" --session replication --order-seed 1703
"$PYTHON" "$P" analyze --run "$RUN/p1"
```

| 文件 | 内容及验收 |
|---|---|
| `manifest.json`、`schedule.jsonl`、`env.json` | 固定 21 组、来源和分组、四格定义、输入/顺序种子、session、软件/硬件、容差、预算、源码与配置哈希；首次运行前检查 `(quartet_id,c,e)` 唯一。 |
| `attempts.jsonl` | 每次尝试记录 `run_id, quartet_id, session, c, e, attempt, source_hash, compile_args, status, failure_reason, input_seed, compile_s, verify_s, workspace_bytes, log_path`。状态如 `ok/compile_error/wrong_answer/runtime_error/timeout/infra_error`。 |
| `blocks.jsonl` | `quartet_id, session, block_id, position, c, e, control_kind, graph_id, captures, device_us, device_id, timestamp`；A/A 图有独立标识。只对通过正确性门槛的格写性能样本。 |
| `costs.jsonl`、`artifacts/` | 唯一尝试 ID 对应源码、参数、启动配置、编译输出、测量日志、实际资源时间。并发时按每张占用卡的区间并集计算卡秒，另列等待、CPU 编译和设备执行。 |
| `quartets.csv`、`reversals.png`、`decision.md` | 每组两次会话的效应、不确定性、分类、失败格，图与决定；汇总从原始记录重新生成。 |

支持按 `manifest_hash + session + quartet_id + block_id` 断点恢复。在临时文件写完一个 block 后原子提交；被打断的半个 block 保留作诊断，重新跑整块。验收程序至少检查 21×4 个**计划**格、有完整状态或注明未执行原因、每个完成 block 每格恰好一次、所有计时为有限正值、训练输出无测试标签。用人工构造的四格延迟 `(10,8,10,12)` 验证分类符号，用 `(10,8,12,9)` 验证同向，用缺格验证不可判定；这些夹具仅用于测试代码。

## 5. P1 分析和是否继续的判断

在同一 session、同一 block 内先算 `d0=log(T00/T01)`、`d1=log(T10/T11)`，然后对 block 取中位数。正数表示编辑更快。交互量 `I=median_block(d1-d0)`；显著交互可以表现为同向但幅度不同。此处希望训练的最强现象是两种上下文的最佳编辑不同。

- 图的横纵轴分别为 `d0` 和 `d1`，显示零线、噪声带、算子族和两次会话。对每会话按完整四格 block 的平衡循环重采样，画技术重复区间；仅 3 个平衡循环时区间较粗，必须同时展示原始 block 和独立会话的一致性。shape 的数量和技术重复次数分开写。
- 每族实际门槛 `δ=max(log(1.03), A/A 的 95 分位)`。一个 quartet 记为“稳定反转”的条件是两会话内均有 `d0>δ 且 d1<−δ`，或均为反方向，而且两次会话方向一致。分类另含同向、微弱/不稳定、不可行。若复测 A/A 的 95 分位超过发现期阈值的两倍，标记测量漂移，换稳定时间窗重跑完整会话。
- 建议立项门槛：至少 16/21 组有两次完整四格；至少 3 个稳定反转且分布于至少两个预先定义的 `(算子族,M区间)` 层，`M` 分 `≤32 / 33–256 / >256`。满足则 `go` 到 P2；覆盖足够但反转不足则 `stop` 这条反转主线，可单独报告连续交互；覆盖不足或漂移未解决则 `inconclusive`，先修测量。同步报告 `稳定反转/全部计划` 与 `稳定反转/完整组`。这些值是资源分配门槛，不能当作跨算子统计显著性。
- 预算先测后估。完整矩阵在 2 会话、12 block 下，A/B 设计最多有 `21×4×2×12=2016` 个计时 replay，另有等量 A/A replay，另外核算预热、捕获和正确性。用 smoke 测得的每组总占卡秒数和固定复跑开销估算剩余作业时长。预算用完输出 `inconclusive` 和实际完成度，不把部分矩阵写作完整实验。

## 6. P2 · 先用小模型检验代码信息值多少钱

**数据划分先于候选生成。** 从仓库训练通路可读的 PyTorch 题库导出 `task_id, source, family_id, template_id, graph_hash, shape_region, split`。按算子语义、归约轴和融合计算图人工审核模板分组；仅变量改名、维度缩放、常量替换的近重复题合为一组。整组划入同一个 split，同一 parent 的四格、轨迹和重放都随 parent 走。P1 的题和派生模板只用于探索或训练。单独保留两套测试：同语义的新 shape 区域、完全未参与训练的算子族。后者用于 P4 的主结论。保存冻结 manifest 的哈希。

**扩展采样的起点。** 从 matmul-epilogue、逐行归约归一化、softmax 类、逐元素生产者与归约消费者等结构中找能实现语义等价编辑的模板。先争取 12 个开发模板，每个 8 个 shape、每个至少一个四格；小/大、整除/尾块按生成前规则取样。初始目标 96 个 quartet，另留 P4 测试任务。新编辑须通过 P1 的正确性与复测规则。保留效应微小和同向样本，记录每个家族的可配对率；开发标签只用于 P2 交叉验证和 P3 超参数选择。预算不足时缩减范围并报告覆盖情况。

**预测任务。** 只给决策时可见的当前实现、PyTorch 语义、两个编辑说明、shape、dtype 和硬件类型；输出一个选择。测试标签通过隐藏的独立复测计算。去除文件名中的 `winner`、模板 ID、结果目录、变体序号提示、耗时和事后 profiler；候选呈现顺序随机且可复现。比较四个方法：

1. 每个编辑对总选训练集更常获胜的一侧，以及每题随机选，两者都报告。
2. 深度 `≤3` 的决策树，输入 shape、dtype、操作类型、tile、整除性、预估临时字节和 launch 数；部署时所有特征都可由候选构造。另报一棵只看 shape/tile 的树，评估廉价领域特征的作用。
3. 冻结的基础 LLM，读取相同结构化信息以及 PyTorch/Triton 源码；固定提示词做零样本选择。
4. 相同基础 LLM，用训练区普通快慢对监督适配；加入或屏蔽代码做消融。按模板留组验证，任何超参数搜索只使用内部训练折。预算紧时先做前 3 项。

主指标为完整可行组的选择损失 `regret = T_chosen/min(T0,T1) − 1`，越低越好。按模板先汇总再等权平均，报告稳定反转组中两个上下文都选对的比例、正反方向的数量、全部计划组的覆盖率和不可行编辑率。把编译失败单独计入可行性评测。只在完整组估计速度的局限要写进报告。

**P2 → P3 默认判断。** 在分组交叉验证的未见模板上，读源码模型相对最强简单基线平均 regret 至少降低 0.02（绝对值，如 0.08 → 0.06），且在过半数可评模板上方向一致。阈值用于选择投入，不代表最终效果。小树持平则优先写调度/成本模型结果；若样本过少导致无法区分，先补新的开发模板，保持 P4 封存。对固定编辑对的穷举最优记录为 oracle 上界，另报有限试验预算下随机/枚举调参的结果和成本。

## 7. P3 · 同预算 agentic RL

### 7.1 训练入口和启动条件

沿用 Uni-Agent Gateway → 多轮生成/验证/修复 → KernelGYM 独立终评 → verl/Megatron 更新的路径。PyTorch 参考类为 `Model`，候选 `kernel_code.py` 定义继承 `torch.nn.Module` 的 `ModelNew`，参考入口为 `Model`。准备 `MODEL_PATH`、设备拓扑、三个分组数据文件、评测服务和每次运行独立的日志/检查点目录。先按 onboarding 跑单题闭环，确认模型实际发出工具调用、更新权重、写出并能重新加载 checkpoint。[上机说明](../../examples/ascend_triton/ONBOARDING.md) · [Gateway 与候选接口](../../examples/ascend_triton/README.md)

下面仅验证标准 RL 通路。使用已准备好的 Ray 集群，评测卡和训练卡分别分配。`MODEL_PATH`、`ASCEND_KERNELBENCH_DATA` 和研究输出盘由目标机提供；核对 repo 中启动器的拓扑和显存要求。`RUN` 跨节点使用时须指向训练端可写的共享目录。

```bash
: "${MODEL_PATH:?set local model path}" "${ASCEND_KERNELBENCH_DATA:?set source parquet}"
: "${RUN:?set shared experiment directory}"
START_RAY=False SMOKE_DIR="$RUN/rl-smoke" TOTAL_TRAINING_STEPS=1 \
  bash examples/ascend_triton/train_megatron_4b_multistep_rollout_n.sh
```

上述脚本从同一源生成很小的 `train_one.parquet` 和 `test_one.parquet`，用途限于接线验证。正式入口应显式传入完整、分离的 train/dev/test manifest，核对题数和哈希，并关闭对封存 test 的周期验证。基座可先沿用仓库的 Qwen3.5-4B，所有臂固定 checkpoint、tokenizer 和工具解析器。训练数据量与拓扑按所在集群填写。[现有 smoke 启动器](../../examples/ascend_triton/train_megatron_4b_multistep_rollout_n.sh)

**必须新增的训练能力**：从只读 parent 快照分叉、把结构化编辑映射为可执行源码、保留逐编辑 token 与 logprob、同批抽取普通配对和四格关系、计算辅助目标并写入 actor 的更新日志。现有 `task.py` 和 `reward.py` 可复用终评与终局奖励。示例 YAML 已设 `reward_mode: kernel_bench`，速度项在默认 `1.2×` 达到上限；全组确认实际加载模式并记录原始速度和饱和率。`staged` 只按完成、编译和正确性分档。用两个均正确、速度落在未饱和区且不同的固定评测 payload 验证奖励单调性，再用故意失败的候选验证终评状态。[配置](../../examples/ascend_triton/task_config_claude_code.yaml) · [奖励实现](../../uni_agent/tasks/triton_op_generator/reward.py)

### 7.2 最小可实现训练目标

每轮从训练题中按固定规则抽样 parent。先生成初稿，仅对有正确实现且能构造语义等价编辑的 parent 采四格；记录分叉比例和筛除原因，同时保留普通从零生成轨迹。为防止归因偏差，所有臂共享同一批初始 parent 及已验证候选；在线 RL 的后续轨迹可随策略自然分化。缓存命中和新评测均记账。模型推理时照常自由修改源码。

一个可实现版本是在同一 actor 上交替训练普通多轮 GRPO 和短编辑选择样本。每个上下文构造仅含可见信息的指令，随机排列 `保留 / 应用` 与答案符号的映射。令 `s_c` 为在决策位置“应用”与“保留”两个符号的 log 概率差，使用可比较的单 token 符号或完整标签序列的条件 log 概率。普通配对损失 `L_pair` 在超过噪声门槛的上下文中预测 `sign(d_c)`（二元交叉熵）；完整四格额外用 `L_int=softplus(−sign(I) × (s1−s0))` 学习“哪种上下文更支持这项编辑”。`I` 来自第 5 节；两会话符号一致且 `|I|>2δ` 时才启用该项。符号交换后先映射回编辑语义再算差值。两会话同向但强度不同的样本也可能贡献 `L_int`。

最小化 `L_GRPO + λp L_pair + λi L_int`，各项对各自有效样本取均值。先导可从 `λp=0.1, λi=0.1` 开始，在 dev 只比较 `{0.03, 0.1}`，各臂给予相同调参预算，记录有效样本数、损失、梯度范数与任务奖励。无有效样本时该项贡献为零。仅对 agent 输出计算策略损失；执行日志、测得耗时和工具响应不能作为目标 token。先用微型合成 batch 验证梯度方向、交换上下文后的对称性和 `λi=0` 的行为，再做一次真实小批次更新。辅助选择任务增强的是同一个生成 actor，是否迁移由 P4 判定。

### 7.3 实验臂与预算

| 臂 | 训练/搜索方式 | 回答的问题 |
|---|---|---|
| Z | 原始模型，多轮工具调用，固定推理预算；另加相同查询预算的 best-of-N | 搜索本身或基础模型能做到什么程度？ |
| T | 标准终局 GRPO | 单纯执行反馈的收益有多大？ |
| S | 在相同基座/任务上实现或接入 ATRL 式片段优势与上下文处理 | 对强的时间序列信用分配方法是否仍有收益？若仅实现部分，逐项记录，按实际实现命名。 |
| P | `GRPO + L_pair`，看到完整方法使用的相同四格源码、独立结果和短选择样本 | 更多真实代码和正确快慢标签本身贡献多少？ |
| I | `GRPO + L_pair + L_int` | 成组干预关系的额外收益是多少？ |
| X | 与 I 同配置，固定真实单格标签，在同类编辑、同一训练 split 内错排第二上下文的关联，以破坏真实配对 | 当四格关系失真时，收益是否消失？ |

X 只改辅助项：将一个 batch 中每组第二上下文的 `s1` 做无固定点置换，保留原组 `sign(I)` 和样本权重；`L_pair` 与真实终局奖励不变。只在同一可比编辑类型且至少两组时置换，I 和 X 共用相同可比较组。额外噪声损失本身可能伤害 X，因此主比较预定为 I 对 P，X 只作机制诊断。另以固定冻结策略先采一批轨迹，给 P/I/X 离线复用，确认代码、token 序列、标签边缘分布、采样次数与更新数一致。在线阶段另记录各策略实际产生的轨迹差异。

**预算账本。** 训练与推理分别冻结 caps：生成 token、评测调用、评测卡秒、训练卡时、更新数和最大墙时。先用 10 个开发 episode 估计单次成本。训练 cap 由这些实测值与可用配额产生，写入 `budget.json` 后再跑全组。共享离线池单独记录创建成本；对每个使用者报告“独立从零建立所需成本”和“摊销后实际增量”两个口径。T/S 保留等价真机预算，可用于独立采样；P/I/X 保持完全相同的测量池和辅助样本曝光。失败、分叉、验证、编译、超时重试和最终核验都入账。缓存策略全组一致，跨臂可见的只有预定共享训练池。少用资源是结果，禁止用额外隐藏评测补齐性能。

先做每臂单种子诊断；正式比较建议同一组至少 3 个训练种子，以同一预算分别训练并保留全部种子。主对照 I/P 优先于扩展臂；删去对照须相应收窄结论。每臂记录查找次数、训练/评测卡时、累计 token、正确初稿比例、每次编辑后速度、独立终评及最终 checkpoint。训练与推理资源单列。

## 8. P4 · 从 PyTorch 到自由 Triton 的盲评

1. **先冻结测试。** 先导阶段即登记保留的任务族。用 dev 上 I/P 逐任务达标差的**不一致率**，模拟成对二元结果；按任务族整簇抽样估计检出预设最小有用差（建议 5 个百分点）的功效，给出 80% 功效所需的任务数及家族数。用多个合理的不一致率/族内相关情景做敏感性分析。若题库无法支持该精度，报告可检测差和宽区间，结果标为探索性。正式测试题数和停止点在观察测试成绩前锁定。
2. **任务输入。** 主测试只给 PyTorch 参考、允许的 shape/dtype/layout 和同一工具集。各臂自行生成 `ModelNew` 并多轮编辑 Triton 源码。训练专用的比较菜单、四格实测和隐藏用例不进入上下文。冻结工具版本、提示、解码、选交付物规则与种子集。在已有 kernel 上优化的 AscendGYM 可作外部补充，记录其初始实现和预算，分表报告。[AscendGYM](https://arxiv.org/abs/2611.17621)
3. **性能参考。** 每题预先登记强基线：优先选可运行且语义相同的官方/手写融合实现，否则用独立调好的 Triton；再登记 PyTorch eager 作次参考。各方法使用同一 `ref_id`。若只有 eager，列入 eager 子表，说明强基线覆盖率；主性能题集在看模型成绩前确定。多 shape 任务按预登记权重（默认等权）计算 `speedup=Σw_j T_ref,j / Σw_j T_candidate,j`，所有隐藏用例均须正确；同时列最差 shape。
4. **推理预算。** 建议开发起点为每题最多 8 次候选真机评测，报告第 1、2、4、8 次的结果；另外冻结每题 token 和卡秒上限（以开发集可行预算校准）。任一上限先到即停止。可在封闭工具里根据可见验证集保存当前最佳；最终提交只能依赖当时已知信息。对保存的快照做事后独立盲评，账本单列核验成本，隐藏结果不回流。对训练种子和测试采样种子使用相同题单；首次生成是否通过单独报告。
5. **唯一主指标。** 在满预算时，`正确且相对强基线 speedup ≥1.05 的任务数 / 预登记主性能任务总数`；阈值在看测试结果前结合 P0 噪声冻结。错、超时、无提交及纯 PyTorch fallback 均为未达标。候选需通过隐藏输入和实际 Triton 执行核验，性能用相同设备、同步和计时边界复测。某个任务的公共 evaluator/基线故障影响所有臂时，保留事故记录，在同等条件下重跑该题所有受影响臂；未恢复则报告未决和最好/最坏界限。
6. **次指标和推断。** 列所有任务的正确率、相对 eager/强基线的速度、首次达标的评测调用与卡秒、预算曲线、编译/精度失败率。对未达标任务按预算截尾，报告到各预算点的累计达标率，避免只对成功题计算“平均节省”。主比较 I−P 按同任务同种子配对，先对同题的种子平均，再按留出家族整簇 bootstrap 计算差值和 95% 区间，另列各独立训练种子的结果；家族太少时并列逐族表和留一族分析。S/T/X 对照及多阈值结果标为次要。若优势只出现在固定菜单或旧 shape，结论限于该范围。

## 9. 交接和研究决定

| 依赖顺序 | 执行 AI 完成后留下什么 | 下一步 |
|---|---|---|
| 第一次上机：P0 + 两个 smoke | `RUN` 路径、环境、源码版本、误差与计时检查、实测成本估算 | 通过后冻结 21 组并跑 P1 |
| 先导结束：P1 | 84 个计划格的状态、两次会话原始数据、A/A、图、失败与 `decision.md` | `go` 才扩展数据；负结果也交付 |
| P2 | 分组 manifest、预测的逐题输出、regret、最强简单基线与决定 | 代码上下文有增益才投入 RL |
| P3 | 完整预算、损失检查、各臂和种子、checkpoint、dev 对照 | 锁定模型选择和盲评方案 |
| P4 | 逐题结果、区间、预算曲线、失败样例、复现实验入口 | 区分现象、决策预测与开放生成三种结论 |

每次结束写 `decision.md`，写明 `stage / run_id / commit与配置哈希 / planned、completed、failed / 卡时与token / 指标及分母 / 决定 / 原始产物路径 / 下条可运行命令或具体阻塞`。保留代码差异或净源码快照，使未提交改动也能复现。不要把第一次碰到反转时的截屏当作决定依据。

**RSI 后续分支。** 只有 P2 观察到规则反复误用，才单开“主动找反例”实验。共用初始模型、规则库、每轮 train/dev 题流和总真机预算，比较“验证成功规则后入库”与“额外按策略寻找失效上下文并收窄规则”。两臂有相同的规则更新机会、轮数和实测额度；每轮只评下一批未见任务上的误用率、覆盖率、净加速与累计成本。规则库冻结/清空可检验收益来自规则更新还是当轮搜索。若主线 P4 已回答研究问题，可独立报告主线。[已有技能共演化方法](https://arxiv.org/abs/2606.16497)

**方法来源。** 与片段信用分配的直接比较见 [ATRL](https://arxiv.org/abs/2610.23950)，与 profiling 奖励的比较见 [Dr. Kernel](https://proceedings.mlr.press/v306/liu26fd.html)。本计划的假设分解、区组随机化与决定记录参考 Kassis、Agarwal、He、Patel 和 Brueckner（2026）的 Scientific Brainstorming 与 Experimental Design 工作流。[Scientific Agent Skills](https://arxiv.org/abs/2609.00065)
