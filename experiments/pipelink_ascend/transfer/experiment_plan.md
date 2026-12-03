# Ascend Triton 跨算子经验迁移实验：一次真机测量能否改善下一题的第一版代码？

2026-12-03。第一轮固定模型权重，比较经验选择方式。主要终点是对**未见算子模板**第一次提交就能正确达速的比例。P1 的 21 个 shape 已经看过，只作为源任务和接线材料。P1 的反转主线已结束。[P1 决定](../results/p1_decision.md)

## 1. 给上机 AI 的交接指令

> 从仓库根目录按第 3 节跑两题 smoke。生成与盲评分成两个进程，所有方法的第一版都落盘后再释放任何评测反馈。对比实际 prompt、模型标识、返回 token 和候选哈希；错题原样留存。接线完成后按第 4 节冻结新任务和两种竞争解释，再采集新源任务、按第 5 节做成对比较。第一轮无需训练。每个阶段都记录运行目录、已完成作业数、资源消耗及停止原因。模型权重、端点、评测服务或强基线缺失时，标明卡在哪一步，禁止把接线成功写成迁移成功。

| 阶段 | 产物 | 可以决定什么 |
|---|---|---|
| T0：CPU 离线重放，已执行 | 从 P1 读出的 A/B/C 和无经验 Z；2 道新 smoke × 4 臂的 8 个请求 | 能否从已测源码构造信息可追溯的经验 |
| T1：目标机接线 | 8 个首次响应与独立终评；每个配对的 token、源码和延迟 | 冻结模型能否生成，评测链能否区分错误与性能 |
| T2：前瞻性迁移先导 | 新源任务的定额测量、按模板留出的目标题、四臂盲评、廉价基线 | 在新模板上，选择有区分力的实验是否优于随机配对 |
| T3：独立确认 | 全新源题/目标题、冻结的门槛、源码与成本、配对区间 | 是否值得把选实验的策略训练为 RL policy |

## 2. 四个实验臂和已完成的离线检查

四臂看相同的新题和输出接口。**B 对 C 是唯一主比较。** A 和 Z 解释普通经验复用和冷启动的效果。

| 臂 | 固定上下文里给模型什么 | 选样规则 |
|---|---|---|
| Z：无经验 | 新题 PyTorch 参考、约束及统一系统指令 | 无源任务记录 |
| A：成功案例 | 每道源题中最快的正确实现及耗时 | 与 B 使用相同试题和测量池，只显示赢家 |
| B：随机配对 | 源题的两种正确代码和各自实测耗时 | 每族一个共同锚点，另一个 probe 从同族候选中均匀抽样 |
| C：按分歧选配对 | 与 B 相同的代码、展示格式和记录数 | 先写下两种解释，在两者预测不同的 probe 中优先挑其它变量最接近锚点的一个；只在选完后读取耗时 |

**这次已跑的 T0。** 固定 `c=0`，GEMM tile 为 `128×128×64`，RMSNorm block 为 `1024`。G 的竞争规则为“一律融合”与“小 M 时拆分”；R 为“一律按行单核”与“单行且 N 足够长时采用分块两核”。脚本用 G 的 `M≤32`、R 的 `M=1 且 N≥4096` 实现后者的适用条件。这些解释来自已经看过的 P1。选样函数只收 shape 等元数据；随后核对已测源码哈希、各格正确性与 12 个完整 discovery block，用每格中位数形成卡片。replication 的计时和目标题结果均不进入 prompt。[选样与经验生成器](prepare.py)

| C 的源题对照 | 共同锚点的记录（µs） | 选中 probe 的记录（µs） |
|---|---|---|
| GEMM，固定 N=K=1024 | M=1024：拆分 68.754，融合 33.197 | M=32：拆分 15.269，融合 18.176 |
| RMSNorm，固定 N=8192 | M=32：单核 8.769，两核 14.666 | M=1：单核 6.153，两核 4.659 |

随机种子 `1704` 下，B 对应的额外 probes 是 GEMM `(1024,4096,4096)` 和 RMSNorm `(512,4096)`。A/B/C 各使用 4 个源 shape、每 shape 测过 2 个候选；A 只显示 4 个赢家，B/C 各显示 8 个耗时，且展示同一套实现。B/C 的经验分别为 7666/7658 个字符，**实际 token 与卡秒尚未配平**。P1 的共享采集开销含其他格和 A/A，本次重放不能证明同卡秒收益。独立抽到与 C 相同的 probe 时保留；禁止为了放大差距更换随机种子。离线检查已通过源码哈希、公开目标与参考类一致性、单次请求格式；未生成模型答案。

**T0 归档。** [经验包](results/t0/packs.json)含选样种子、源任务 ID、P1 manifest 哈希和 Z/A/B/C 的完整提示材料。[离线请求清单](results/t0/requests.json)含两题四臂的 8 条请求，模型字段为占位名 `offline-validation`。T1 上机时用真实服务的模型名重新渲染请求。已同步经验包的环境可在步骤 A 用 `cp "$T/results/t0/packs.json" "$RUN/packs.json"` 代替运行 `prepare.py`。

## 3. T1 · 两题 smoke，可直接运行

需要可读的仓库、Python 3、允许使用的内网模型服务（本脚本用兼容 `/v1/chat/completions` 的接口）以及 KernelGYM。源数据准备和请求渲染只需标准库。服务必须支持固定模型版本、`seed`、`n=1`、至少 4096 个输出 token 和足够的上下文。若目标机只有 checkpoint，可在其已配置的推理环境提供等价的单轮服务。不要套用已有多轮“生成—验证—修复”的 harness；直接复用它的独立终评客户端。[首次生成入口](first_pass.py) · [仓库的评测接口](../../../uni_agent/tasks/triton_op_generator/kernelgym_client.py)

**步骤 A。在 repo 根目录生成证据和请求。** `RUN` 选新目录；两个 smoke 目标为 row-centering 和 GEMM 后按行缩放。公共输入契约和参考类在 `smoke/tasks.json`，评测侧的 `get_inputs` 单独保留。这两题永久标记为接线题。

~~~bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
T=experiments/pipelink_ascend/transfer
RUN="$(mktemp -d "$PWD/transfer-smoke-XXXXXX")"
: "${POLICY_MODEL:?set the served local model ID}"
python3 "$T/prepare.py" --seed 1704 --out "$RUN/packs.json"
python3 "$T/first_pass.py" render --packs "$RUN/packs.json" \
  --tasks "$T/smoke/tasks.json" --model "$POLICY_MODEL" --seeds 71 --out "$RUN/jobs"
echo "$RUN"
~~~

**步骤 B。生成全部首稿。** 每道目标题、每个种子在各臂采用相同温度与输出上限；请求顺序已按题内随机化。只有公开题面、统一系统指令、经验进入模型；每次独立会话，无工具、历史消息、检索或目标题真机调用。只接受第一条回复；允许确定性去除包住整份源码的一层 Markdown 围栏。空输出、截断、语法错误、错误类名、工具调用都保留。服务若不支持所需参数，换用支持的内部端点或冻结适用于全臂的新配置，重新渲染新批次。

~~~bash
: "${POLICY_BASE_URL:?set internal URL ending in /v1}"
python3 "$T/first_pass.py" generate --run "$RUN/jobs" --base-url "$POLICY_BASE_URL"
~~~

若服务需要认证，使用已有环境变量 `POLICY_API_KEY`。每次返回后写 `response.json`、`kernel_code.py` 和带请求/候选哈希的 `done.json`。已完成请求可恢复；发现部分提交先按服务日志确认是否已返回首稿。候选丢失且无法恢复则记录缺失，单列事故；禁止选择第二个更好的答案。

**步骤 C。独立终评。** 在可访问评测服务的环境中设置 `KERNELGYM_SERVER_URL`，其余路径指向刚完成的同一批输出。以下为 smoke 示例。传输或服务故障时重评同一份源码。评测服务产生的 candidate 错误计入失败。检查 JSON 的 `status/compiled/correctness/decoy_kernel/speedup` 及延迟单位；CLI 正常退出只代表拿到了响应。对 tool call、空代码或截断先依 `done.json` 标为协议失败，避免把意外可执行的残片计为成功。

~~~bash
: "${KERNELGYM_SERVER_URL:?set internal evaluator URL}"
for target in row_center gemm_row_scale; do
  for arm in Z A B C; do
    job="$RUN/jobs/$target-71-$arm"
    if ! python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["finish_reason"]=="stop" and not d["empty"] and not d["tool_calls"] else 1)' "$job/done.json"; then
      echo "protocol_failure $target $arm"
      continue
    fi
    python3 uni_agent/tasks/triton_op_generator/kernelgym_client.py \
      --reference "$T/smoke/$target.py" --kernel "$job/kernel_code.py" \
      --entry-point Model --backend triton --enable-triton-detection \
      --correctness-trials 5 --performance-trials 100 --output "$job/evaluation.json"
  done
done
~~~

这是链路验证，不根据 8 次结果决定发表方向。对每种参考单独验证一个已知正确的控制实现和一个故意错误的控制实现。只要基础设施能区分二者，并能保存各臂真实产物，错题也是有效 smoke 结果。所有臂都无法产出可运行代码时，先用开发题定位模型能力、生成长度、环境或接口问题，正式题暂缓。

## 4. T2 · 前瞻性数据与公平比较

**先登记来源，再看标签。** 物理分开 `source_pool`、`target_dev`、`target_confirm`。一个 PyTorch 模板及其换名、换 shape、换常数或等价分解全部随根模板分组。用 canonical graph/人工复核、参考源码哈希和来源 ID 去重，不能只比较文件名。源与目标可共享“需要归约”“有矩阵乘”这类可迁移机制。记录近迁移（共享机制、新计算图）和远迁移（不同机制）两层，主张“未见族”时整族留出。已经讨论过的 P1 题、两道 smoke、用来调提示或排障的题均禁止进入确认集。

**建议先导规模。** 用至少 4 个新源模板覆盖 ≥2 种可解释的调度决策，每模板预登记 1 个锚点与 ≥4 个可选 probe；用不少于 4 个留出目标模板，每模板至少 3 道任务，设置 2 个生成种子。四臂起步为 `4×3×2×4=96` 个首次提交。至少采用 3 个预先登记的 B 选样种子观察随机样例敏感性，可复用完全相同的请求和首稿；含额外 B 重复的实际调用总数另记。目标数据可取目标机上的公开 PyTorch 题库，先导可从 layer norm、归约后广播、矩阵乘后门控、逐元素后归约等候选中按分组规则取题；仓库未携带完整题库。每个题的 shape 契约、输入分布与 dtype 在方法共享的公开题面明确给出。

**冻结 C 的选择策略。** 每个新源模板写两条可计算规则 `h0(metadata), h1(metadata) -> preferred_edit`，登记分歧集合、共同锚点、tie-break 和预算。两种解释最好从开发资料提出。选样器在只含 shape、dtype、布局及候选定义的表上出一份 `selection.json` 并保存哈希，然后才允许运行候选或打开历史结果。C 优先选择两条规则预测相反、且除目标变量外与锚点最接近的 probe；无分歧则按固定种子退回均匀采样并记录。B 从同一个可行池抽样，A 用 B 的实测池只展示赢家。对新源任务要替换当前仅支持两族的 `prepare.py` 选择配置；冻结的新实现和 manifest 属于该阶段交付。C 不因自己选中的测量结果“没有分歧”而改选下一组。

**控制三个会把 C 做强的混杂因素。**

1. **调用数与成本。** A/B/C 同源模板、同锚点、同候选数和正确性门槛。预先用独立 smoke 估计每类 shape 耗时，在相同估算成本区间内构造 B/C 候选池；给各臂相同的源侧卡秒上限和调用上限，失败、编译、重试和选样开销入账。超出上限的结果不进入经验。先导报告“等调用”及“等卡秒”两种口径；占卡时间分为采集、推理、盲评。公共测量池记录物理成本，各臂另报从零获得其选中记录的成本。
2. **提示长度与信息。** 在真正的 tokenizer/chat template 上检查 B/C 实际 prompt token，固定示例数、代码片段顺序、精度和上下文上限，预定题内长度差建议 ≤2%；超出先调整统一格式，再冻结请求。A 只展示赢家，往往更短；另设长度匹配的辅助 A：给 A/B/C 同一中性完整候选代码目录，A 只附赢家标签，B/C 附配对标签。主比较仍为 B/C。Z 单列为无经验参照。所有方法共享模型版本、输入顺序规则、系统指令、最大输出长度，保证没有自动上下文截断。
3. **shape 多样性。** C 可能只是多看到了小 `M` 或长归约。增加 `B-strat`：按 C 的 shape 分箱、同族与预计成本匹配，箱内随机选，给出相同格式的成对观察。某个箱只剩唯一候选就如实记录 B-strat=C；若大部分都重合，该源池无法区分两种选样机制，扩充新源池或收窄结论。正式阶段增加 `C-hide`：保留 C 的代码、shape 及顺序，屏蔽配对测量值，以检验真正的真机反馈有没有贡献。

**廉价基线。** 对具备至少两种可执行调度的目标题，预先实现公共的两个候选；决策树只看 shape、dtype、布局、静态字节/launch 数，从 source 学习选择。报告可覆盖模板比例、选择 regret 和含模板构造在内的成本。在这个共有候选子集比较 LLM 选项与树；自由源码生成仍是所有目标题的主要任务。若树无法表达某个新算子，将其列为覆盖缺口，不能拿这个缺口当成 LLM 的速度优势。

## 5. 盲评、继续条件与结果解释

**独立评价。** 目标生成开始前冻结模型 checkpoint、tokenizer、采样种子、候选接收规则、目标任务、正确性容差和性能参考。先给全体首稿做哈希，将输出映射为盲 ID，再随机交错各臂测量。每题用相同隐藏输入、设备/驱动、缓存策略和语义契约；包含独立随机种子、尾块和数值边界。执行检查核实计算发生在 Triton kernel 内。强基线固定为同设备上预验证的官方或独立调优实现，另报 PyTorch eager。没有强基线的题提前登记为 eager 次表。微秒级边界按 P1 经验做相同程序 A/A 及独立会话复测。统一保留超时、编译失败、错误输出、fallback 和空提交。

**主指标。** 在预登记的强基线题集上，`首稿全正确且 speedup ≥ τ 的任务比例`。建议先在开发任务冻结 `τ=1.0`（首稿达到强基线），用同步的相同计时方法计算 `T_ref/T_first`；若开发集全臂地板效应，可在开封确认集前改用一个更有辨别力的 τ，公开记录原因。多 shape 题须全正确，速度采用预定权重的总参考耗时/总候选耗时。主要效应为 `C−B` 的达标率百分点差，先对同题种子平均，再按模板等权。每题配对报告“仅 C 达标”“仅 B 达标”“两者均达标”“均未达标”。次指标包含首稿正确率、正确且更快的任务数、双方都正确子集的延迟比、相对 eager 的达标率以及卡秒/token。仅在正确子集的提速不足以支持总体提升。

**继续/停止。**

- **T1 → T2**：模型首稿、候选哈希和独立结果可对应，服务能检出负例，B/C 的 token 与预算审计通过；冻结新清单。T1 的两个目标题即使 C 都胜出，也不计入效果证据。
- **T2 → T3**：建议以 `C−B ≥5 个百分点` 且过半数目标模板的差值为正作为工程门槛；同时报告全部模板、A/Z、B-strat 和种子敏感性。正效应若只由少量边界计时、一个目标模板、某个随机 B 或更高昂的源测量驱动，判为 `inconclusive`，先在独立开发批解决该因素。B-strat 或静态规则在覆盖子集持平时，把收益解释为覆盖或规则复用，单列真实反馈的贡献。
- **T3 → RL**：锁定策略和超参数，用全新模板确认 C 对 B 的收益。根据先导中题内配对不一致率与模板相关性规划样本量，按目标题模板整簇计算 95% 配对区间，同时列逐模板和留一模板结果。独立确认中主差值的下界大于零、点估计达到预定最小收益、且相同卡秒下对 B-strat 和 C-hide 仍有优势，才训练选实验策略。样本量无法区分有用收益与零时记 `inconclusive`；精度足够且上界低于最小有用收益时记 `stop`。
- **后续训练任务**：policy 的动作为选择源 probe，回报来自后续独立开发算子的首次生成质量，同时扣除评测成本。训练、选 checkpoint 与最终盲评使用三批独立任务；递归自改进不是这个验证成立的先决条件。

**每次交接至少留下** `split_manifest / hypotheses / selection / packs / request hashes / first code hashes / blind evaluation / cost ledger / paired table / decision.md`。在结论中分别注明“源题经验改变了哪些信息”“下一题是否首次达速”“多花多少源侧卡秒”。缺少最后两项就只能报告离线可行性。

方法定位：GPU Forecasters 检验选择性预测能否节省当前搜索的真机预算；daVinci-kernel 检验可验证的成功技能能否复用。本实验特意把评价放到未见目标收到反馈之前，并以同预算的随机成对记录作主对照。[GPU Forecasters](https://arxiv.org/abs/2605.31464) · [daVinci-kernel](https://arxiv.org/abs/2606.16497)。实验分组和预先决定规则参考 Kassis、Agarwal、He、Patel 与 Brueckner（2026）的 Experimental Design 工作流。[Scientific Agent Skills](https://arxiv.org/abs/2609.00065)
