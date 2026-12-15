# Ascend Triton 生成模型的 RL 研究选题评审

2026-12-15 · 评审对象为 [实验计划 v3](ascend_dsl_evolution_exp_plan_v3.md) · 仓库版本 `12d82ad` · 目标为 2027 年上半年投稿 CCF-A 主会长文

**建议保留 v3 的测量协议，暂停把技能库自演进当作主贡献。** 优先验证一个会改变训练决策的问题。给同一算子生成多份 Triton 实现时，下一笔 NPU 时间投到新 shape、重复计时，还是停止测量，哪种选择最能让 RL 奖励与部署目标一致？

如果能够在同等总卡时下，让关掉额外验证器的模型在未见算子上首次提交就更常达标，主投 NeurIPS。若主要收益来自可执行分派器，并且在真实负载上可回本，优先考虑 SC。若最强成果是发现并复现真实生成代码的缺陷、降低测试成本，优先考虑 ICSE。三条路线择一，不把同一稿件同时投给多会。

## 1. 现有数据能支持什么

### P1 支持继续考察 shape，但还没有验证跨算子的分派器

按 [原始配对表](ascend-interaction-p1-20261203T030153Z-xfPWQO/p1/quartets.csv) 的预设分类，21 组中 15 组方向一致，6 组弱或不稳定。在固定 shape 下换两个父配置，0 组出现稳定方向反转。这个实验没有排除更广泛的父实现效应。小 M 的已分辨 GEMM 只有 2 个，不能据此把 32 定成跨算子的通用阈值。

更直接的问题是类别不平衡。行归约族的 8 个已分辨样例中，7 个单核更好。始终选单核就有 **87.5%** 准确率，超过 v3 E2 的 80% 门槛，却错过唯一值得拆分的样例。这是对旧开发集的反例，不能充当 E2 留一算子结果。应衡量相对最佳固定策略的收益、放弃决策的成本和最坏回退幅度。

### T2a 没有验证“模型知道明确规则却不遵守”

核对了 [36 条实际请求](transfer-t2a-20261203T092701Z/jobs/requests.json) 的消息。C 给出 GEMM+bias+ReLU 的两组源数据和实现，M=32 时拆分 15.269 μs、融合 18.176 μs。新题是 SiLU 或 residual。提示没有直接给出通用阈值规则，也没有要求优先最小化设备图回放时间。原实验能证明这套示例未改变首稿调度。模型是否知道规则、是否会执行，以及执行是否有益，仍需分开检验。

下表直接比较**两种参考实现**。每格是两次独立会话各自的中位数，单位 μs。G 为预分配后的图回放，E 为调用完整 ModelNew 的计时。两者使用不同的执行边界。

| 任务 | G 拆分 | G 融合 | E 拆分 | E 融合 |
|---|---:|---:|---:|---:|
| SiLU，M=32 | 15.08 / 15.31 | 17.91 / 18.29 | 162.08 / 157.66 | 100.62 / 101.16 |
| residual，M=16 | 26.36 / 26.59 | 30.33 / 30.50 | 166.98 / 152.71 | 109.22 / 100.33 |
| SiLU，M=128 | 12.61 / 12.99 | 14.81 / 15.15 | 162.06 / 156.49 | 100.36 / 100.58 |
| residual，M=256 | 41.38 / 42.33 | 43.47 / 44.33 | 165.26 / 154.34 | 105.45 / 101.00 |

四个 GEMM 中，G 有三个拆分胜、一个未分辨，E 全部融合胜。尤其是 SiLU 的 M=128，G 也支持拆分，已偏离从 ReLU 提炼的简单规则。E 下这四例看不出按 M 切换的价值。G 和 E 同时改变了图捕获、调用和缓冲管理，无法把反转全部归因于分配。若生产使用图回放，就按图回放重新定义目标。若按 v3 用完整 forward，就让问答、生成、建库、奖励和终测共享该口径。

原始材料包括 [G 计时实现](experiments/pipelink_ascend/transfer/t2a/measure_refs.py)、[E 计时实现](experiments/pipelink_ascend/transfer/t2a/measure_drafts.py)、[参考汇总与噪声线](transfer-t2a-20261203T092701Z/paired_table.json)、[E 会话一](transfer-t2a-20261203T092701Z/drafts/session1.json) 和 [E 会话二](transfer-t2a-20261203T092701Z/drafts/session2.json)。

### 奖励回放发现了两个方向相反的风险

用 [示例配置](examples/ascend_triton/task_config_claude_code.yaml) 和 [Triton 奖励实现](uni_agent/tasks/triton_op_generator/reward.py) 重算 36 个已编译、正确且非伪实现的首稿。此时总奖为 `0.70 + 0.30 × min(speedup / 1.2, 1)`。在每个任务和提示臂内配对种子 71、97，共 6 个任务实例 × 3 臂。每对的消息完全相同。E 要求两会话同向且各自绝对对数差大于该题噪声线。

| 18 对相同提示的两份代码 | E 可分辨 | E 未分辨 |
|---|---:|---:|
| 奖励相同 | 2 | 7 |
| 奖励不同 | 0 | 9 |

18/36 份达到 1.2× 上限。两个可分辨对都来自同一 softmax 输入，其中一对刚过线。去掉上限后，这两对的原始 speedup 排序对 E 一对同向、一对反向。其余 16 对也各有不同的原始 speedup。**单独放开上限既能找回差异，也会给大量未分辨的差异赋予顺序。** 未分辨表示证据不足，不能记成错误。远程 KernelGYM 和本地 E 的设备状态、参考与计时协议可能不同。

这是对冻结模型首稿的事后分析。没有真实训练组、跨 shape 复测或权重更新，不能据此估计生产误奖率。若使用标准组内标准化，在两候选情况下，忽略 epsilon 后，非零分差大小几乎不影响标准化优势的绝对值。应首先核对生产组大小、标准化、loss mask、奖励版本及截断，不能凭配置推断实跑情况。

## 2. 近两年哪些工作改变了判断

以下按与决策的关联选取 2025–2026 年公开论文。带会议名的条目已核对正式论文集，其他条目按公开预印本讨论。论文中报告的速度不能跨后端、任务集或计时方法直接比较。

| 工作与原文 | 已有证据及对选题的影响 |
|---|---|
| [CURE，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d38653cdaa8e992549e1e9e1621610d7-Abstract-Conference.html) 和 [Information-Gain Rewards，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2463/) | 编程者与测试生成器共同学习，以及按信息量和多样性筛测试，已有先例。“再训一个出题模型”要对比固定边界和测试多样性方法。 |
| [Kevin，2025 首发、ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86ba836d4c5dd859d795a172911745e2-Abstract-Conference.html) 和 [Dr. Kernel，ICML 2026](https://proceedings.mlr.press/v306/liu26fd.html) | 多轮内核 RL、回合信用分配、KernelGYM 和 profiling 奖励已经有成熟对照。 |
| [EvoKernel，ICML 2026](https://proceedings.mlr.press/v306/zheng26h.html) 和 [KLineage](https://arxiv.org/abs/2605.28213) | NPU 跨任务经验检索、带适用条件的已验证优化技能已有工作。KLineage 还用未参与提炼的实例检查迁移。条件动作应与强固定配置比较。 |
| [daVinci-kernel，§3](https://arxiv.org/html/2606.16497v3) 和 [KernelZero](https://arxiv.org/abs/2609.33074) | 前者联训技能选择、使用、总结，并注入技能重跑原题验证。后者根据生成模型弱点持续生成训练任务。两者分别覆盖技能和任务共同演进。 |
| [AscendLLM，§3–5](https://arxiv.org/html/2612.09625v1) | 12 月 6 日公开。已有 Ascend C 技能与元技能 RSI、条件／策略／证据、边界输入、配对执行和受控验收。其 RFT 挑选通过验证的完整轨迹继续监督训练。在线 Triton GRPO 中如何估计优势仍有研究空间。 |
| [ATRL，§4–5 与附录](https://arxiv.org/html/2610.23950v1) | 同为 Ascend Triton。段级混合奖励、知识库、全正确才计速度、按 shape 汇总性能都已公开。固定多 shape 和全通过门控应是基础对照。 |
| [CAKE，§6](https://arxiv.org/html/2608.12629v1) 和 [Auto-KForge，§3.3](https://arxiv.org/html/2612.15895v1) | CAKE 已用分桶、guard、fallback、留出形状和含分派开销的评测。Auto-KForge 在生成中优化主用例并约束其他用例的性能下限。B3 需共享同一组候选，B2 可加入主用例和次用例下限。 |
| [AgentKernelArena](https://arxiv.org/abs/2605.16819) 和 [KernelQuest](https://arxiv.org/abs/2611.38125) | 已有完整 agent 在未见输入配置上的评测，也有系统揭露无效加速的 Triton 验证器。仅做多 shape 测评或举例说明跑分失真，贡献有限。 |
| [Reinforcement Learning for Code Optimization](https://ai.meta.com/research/publications/reinforcement-learning-for-code-optimization/) 和 [LEAP](https://arxiv.org/abs/2608.01804) | 前者已研究计时噪声、离线模拟、奖励设计和 GRPO 稳定性，后者在 kernel RL 中做难度剪枝和组内排名。换奖励曲线或排序损失应当作为对照。 |
| [Audit Where Hacks Pay](https://arxiv.org/abs/2610.35716) 和 [Which World-Model Errors Matter，§4](https://arxiv.org/html/2611.36982v1) | 前者分配强验证预算并分析修正的方差，后者按预计优势变化选择复查哪些组。把问题限定为同一组内如何选择输入、重测次数和停止时点，并验证单位成本的真实学习收益。 |

研究空缺是可证伪的判断。当前检索没有确认已有工作在 Ascend Triton 在线 RL 中同时做组内候选的输入选择、噪声复测和最终无工具迁移。这个组合本身不足以证明新颖，关键是识别静态预算什么时候必然浪费，以及适应性选择能否解决这个问题。

## 3. 我会优先做的论文

**工作题目**　*Another Shape or Another Timing Run? Learning to Verify Triton Kernels under a Fixed RL Budget*

### 目标和机制

已有的[改写奖励计划](kernel_edit_reward_exp_plan.md)问的是如何根据一对父子改写选择测试。本提案改为考察同题、同提示、同策略版本的一整组最终候选。能用现有的终局奖励接入，不依赖每条短轨迹都有可恢复的中间改写。模型只看到接口、合法输入域、目标运行方式和一个示例。额外测量只供训练端打分。若题面只承诺单一形状，先修正任务合同或排除该题。

**可检验假说**　测量预算的最优分配依赖于候选实现之间的差异。一组候选在尾块、mask、stride 和分派路径上分歧很大，换一个合法 shape 可能直接推翻正确性结论。另一组候选结构相近、用时相差 1%，在已有 shape 上交错复测可能更有价值。若编译结果已经足以区分，或两种探测都无法改变判断，应把预算让给下一组。对所有组一律增加测试可能浪费训练吞吐。

1. **定义训练参考。** 开发期对一批真实组建立候选 × 合法输入 × 独立计时块的密集测量表。先用与目标一致的完整 forward，另存设备图计时。按算子定义目标分布，真实频率缺失时预先固定分层权重。最终隐藏用例只用于最终评测，不参与开发参考、特征、阈值和早停。
2. **分开正确性与速度。** 对编译失败、可重现的数值错误和设施故障分别记账。只在通过相应正确性检查后比较速度，确保所有正确候选优先于已知错误候选。未知风险用独立随机审计估计。几个点通过不意味着全域正确。
3. **从程序选输入。** 从组内各份源码提取块长、取整、尾掩码、临时张量、launch 数、分支谓词等。只在接口合法域内生成跨越不同分支的输入，对所有仍可比候选用同一输入和种子。新 shape 需要重编译或分配大缓冲时计入成本。不能解析的动态表达式退回固定边界抽样。
4. **从噪声选复测。** 用 A/A、同形状交错时延差、跨形状分歧、当前剩余预算，预测增加一个合法 shape 或一个计时块，分别会减少多少组内优势误差。用历史训练算子的密集表模拟两种动作，跨算子交叉拟合轻量回归器。固定规则先行，学习式选择器需证明额外收益。
5. **对齐训练器。** 先做组内同步的终局重打分，保留原有 token mask。两份代码都正确而速度证据不足时，可收缩速度分差或令速度项并列，保留可用的正确性信号。按真实训练器重算优势，确认收缩后没有被组内标准化完全抵消。若只有两份候选，直接试并列或在标准化后按置信度加权。
6. **验证是否学进模型。** 在未见算子和留出族上关掉额外验证器、动作库和二次采样。只按首次提交计分。再单列生产式多轮的成本与效果。新方法只有开工具时赢，就只报告推理系统收益。

### 可以写成方法的最小数学对象

令一组有 m 个候选。固定训练器的奖励变换、组内归一化及掩码，密集训练参考计算出的优势向量为 A*。部分观测 H 下的估计记为 Â(H)。离线损失取每候选平均平方误差，也报告正确性误放、稳健排序错误、漏掉的稳定差异和未分辨比例。若优势全部为零，仍计入误差，单列产生虚假非零优势的比例。

对可选测量 a，估计

```text
V(a | H) = E[ L(Â(H), A*) − L(Â(H ∪ observation(a)), A*) | H ]
           / E[新增 NPU 卡秒 | H]
```

用开发数据冻结停止阈值，低于阈值时停止。它是一步决策近似，没有全局最优保证。选择预计能纠正判断的测量，避免仅仅追逐能让当前分差变大的样例。离线重放时必须对同一批候选、同一份完整参考打分，并另留独立测量块检查参考自身的稳定性。

理论动机可以先在双正确、同口径、固定样本数、独立形状和独立计时噪声的简化场景下验证。设两份实现配对对数时差的跨形状方差为 B，同形状计时噪声的平均方差为 W。取 k 个形状，每形状 r 次配对复测，则均值方差为 B/k + W/(kr)。若每个新形状有固定开销 c₀，每次复测耗费 c₁，预算 T=k(c₀+r c₁)，连续近似下最优重复次数为

**r* = √(W c₀ / (B c₁))**，假定 B、W、c₀、c₁ 为正，结果需要受预算、整数及最小测量次数限制。

因此当新形状昂贵且噪声大时多复测，当形状异质性大时增加覆盖。这个经典抽样推导本身不构成论文贡献。它给出强解析基线，并指明要先看不同组的 B/W 是否真有明显差异。它不能直接用于非线性的全通过、分位数、归一化优势或自适应停止。实际模型要与全局固定最优配比、按族估计的配比都比较。

**选择偏差。** 定向找错可用于排除确证错误，定向抽取的困难输入均值不可充当部署速度。首版把定向正确性检查和独立随机分层性能样本分开。若后续让选择器也采性能样本，保留随机探索、记录选择概率和停止条件，单独检验偏差。有限样本的平均速度无偏也不能推出全通过率、GRPO 优势或策略梯度无偏。优势误差只是中间指标，最终结论由训练后模型决定。

### 强对照与最少训练量

| 对照 | 要排除的简单解释 |
|---|---|
| 生产原配方、只改全正确门控、只换速度映射 | 改善来自修正 1.2× 饱和或错误给分 |
| 固定随机多 shape、固定强边界、最优固定新形状与复测配比 | 多验几个用例或标准工程规则就足够 |
| 按算子族 B/W 分配、只换 shape、只复测 | 需要利用当前组的具体候选和证据吗 |
| 按通过数或预计优势变化挑整组做全验 | 较强的已有预算分配方法能否解释增益 |
| 同一选择器打乱候选特征、去掉噪声特征 | 结构和噪声信息各自的贡献 |
| 全量训练参考 | 离线参照成本与可达到的判断质量，不能当作同价对手 |

所有对照先在同一批记录上回放。线上只训练最强简单对照和所提方法，能承担时加生产基线。所有臂固定模型可见信息、候选机会和奖励映射，等总卡时为主、等更新数为辅。训练卡、推理卡和评测卡分列，另列墙钟、排队与重编译。把节约评测卡秒但增加训练空等的情况判为系统代价。不能仅凭回放宣称提升 RL。

## 4. 何时停、何时切方向

以下数字是我建议的投入门槛，供首次看新数据前冻结。小样本只用来决定是否追加资源，不作为发表标准。

| 截止日期 | 最小实验 | 决策 |
|---|---|---|
| 12 月 18 日 | 恢复真实 run 和同组代码。核对组大小、奖励、case_summary、标准化、loss mask、清理策略。先用 4 题核对 G、E、实际 KernelGYM 的时序和用例。 | 无完整组就用同一 checkpoint 重新采冻结组，标为新采。单形状任务没有合法变化域就排除。若主要是测量口径错位，先修口径再做下一步。 |
| 12 月 29 日 | 24 个独立开发算子，至少 3 族。每题预选一组、保持实际组大小。初扫 8–16 个合法输入，加入两会话和 A/A。记录单例通过但跨形状失败、明确排序反转、饱和漏分和不可判。 | 至少 4 题、跨 2 族存在可重复且影响奖励方向或抹去可靠差距的问题，且可判率 ≥80%，再做选择器。比较修好口径和上限后的同预算固定基线。无残余空间则停。若大多不可判，先查噪声。 |
| 1 月 15 日 | 在独立开发算子上模拟固定、分层、整组复核与自适应策略，做成本曲线和参考重复性检查。 | 同成本下较最强简单对照降低优势均方误差 ≥20%，或达到同误差省 ≥30% 评测卡秒，且不增加确证错误漏放，再开训练。只有固定边界有效就保留简单方案。 |
| 2 月 15 日 | 两臂一训练种子短跑，步数按实测学习曲线确定。冻结相同推理预算，做无工具首稿评测。 | 若离线有利、线上在有效更新后无提升且吞吐下降，停扩训。若跨族方向一致且无正确性损失，补独立种子、锁定确认池。 |
| 3 月中至 4 月中 | 至少 3 个独立训练种子，记录每种子效应。按开发集估算所需独立算子数。确认池只开一次。 | 仅当未见算子上同总卡时主指标可靠改善，才主张训练有效。若只有验证更省或分派更快，改投验证或系统方向。4 月中完成内部稿。 |

**主指标建议。** 以独立算子为单位，所有隐藏正确性用例通过，且两个独立会话在预注册负载上的完整 forward 加权对数加速都超过相对强参考的噪声线，计为首稿达标。强参考缺失时单列 eager 层。同步报告全通过率、共同正确子集上的速度分布、每个达标算子总成本。二元主指标若功效不足，需在开确认集前扩大题池或缩窄结论。40 题提高 5 个百分点只多 2 题，v3 的 0.44 SD 是连续配对指标的近似，不能移用。报告按题配对区间和各训练种子结果，形状与计时块不能当成独立算子。

## 5. 另外两条路线怎么取舍

**第二选择是保留 v3 的跨算子 guard。** 先给每题固定同一份父实现、同一对候选、同一执行器。只改变选择规则，比较永远不改、训练集最佳固定选项、手写阈值、跨算子学得的规则、同预算逐题少量实测及逐形状最优参考。先证明在相同部署计时下确有值得分派的形状，再看跨题迁移。报告从不适用到最终命中的全部分母，不能只看被调用子集。计入分派、临时缓冲和回退路径。模型原实现可能本就错误，回退也要在隐藏输入上验数。外部保留什么知识，可以用跨部署环境复测回答，例如固定同一输入，换图模式或工作区复用策略，比较只重新校准 guard 和重训模型各自的成本。

算出跨题回收期。设额外建库成本为 F，逐题搜索和用库每题成本分别为 b、c。若质量同等且 b 大于 c，回收题数为向上取整的 F/(b−c)。若没有正的节约，谈不上回本。按真实任务匹配率计算 c，并把人工模板作者工时单列。若多族的完整 forward 能超越强固定策略与同成本逐题搜索，且无需 RL 即可复现，我会调高这条系统路线的优先级。

**第三选择是 RSI。** 若有足够实践数据，研究让模型更新“下一次应在哪些输入检验这类实现”的规则。变化对象明确为验证策略，固定最终裁判和密封题池。它必须超过训练前静态规则、用等量新数据离线一次更新、随机或打乱历史更新。多轮更新各自在下一批独立新任务上验收，报告负迁移和回滚。如果一次更新已拿到全部收益，就只主张一次校准。

v3 现有 E4 建议修正三点。

- R 为纯 RL，L 为锁库，V 为更新库。V−L 检验轮间更新，L−R 检验固定库，V−R 是合计效果。用“V 或 L 赢 R”无法识别演进的边际价值。每臂计入构库和更新扫描成本，补同预算离线重拟合。
- 原文的“四格”实际是 3×3 且缺少 L。最小有用交换为 R、L、V 各自训练后配无库和同一冻结库。再把 V 的末版库给固定模型，隔离纯推理收益。若声称内化，补训练时随机撤库或同信息蒸馏对照，避免把突然撤掉接口的分布变化误读成没有学习。
- E3 的文本臂按 token 截断可能删掉关键规则。保留一个简短、完整的规则臂和一个先选调度再填代码的结构化臂。B3 与 C 必须有同样的候选实现，盲比谁选得准。否则模板质量、接口和决策规则无法分开。

**数据池风险。** [AscendKernelGen 的 NPUKernelBench](https://arxiv.org/html/2601.07160v1) 列出 158 题，其中 Foreach 53 题。只算 v3 列出的 Norm、Activation、Loss、Reduce、GMM 五类，总数为 16+14+4+4+17=55，尚未做动态形状、去重或训练污染过滤。若只靠这五类，填不满 40+10+40。若扩到全部族，需另报可匹配动作的比例。[ATRL 表 2](https://arxiv.org/html/2610.23950v1) 引用 AscendOpGenAgent，实际使用 20+33+31+11=95 题，不能用同名认定两套题一致。[CANN Bench 论文版](https://arxiv.org/abs/2607.20518) 有 53 算子、1,060 用例，不能一概假设每算子都有 50 个不同形状。冻结仓库提交、题目 ID、语义去重组和每题不同 shape 数。

## 6. 2027 年上半年投稿窗口

按 CCF 第七版的[人工智能](https://www.ccf.org.cn/Academic_Evaluation/AI/)、[软件工程](https://www.ccf.org.cn/Academic_Evaluation/TCSE_SS_PDL/)和[体系结构与高性能计算](https://www.ccf.org.cn/Academic_Evaluation/ARCH_DCP_SS/)目录查主会长文。以下日期沿用各官网的日历日期和时区，未把往年日期当作 2027 年通知。

| 会议 | 摘要 / 全文 | 适合的成果及时间风险 |
|---|---|---|
| [IJCAI 2027](https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/) 和 [ICML 2027](https://icml.cc/Conferences/2027/Dates) | 1 月 4 / 11 日，1 月 14 / 22 日 | 分别于 4 月 21 日、5 月 3 日通知。按 v3 进度不建议赶。 |
| [ASE 2027](https://conf.researchr.org/dates/ase-2027) | 3 月 4 / 10 日 | 验证和实证方向。6 月 10 日首次通知，重大修改后最终通知 7 月 27 日。若要赶这个会，2 月中前应已有成体系的测试研究结果。 |
| [SC 2027](https://sc27.supercomputing.org/program/papers/) | 3 月 25 日 / 4 月 1 日 | 适合能证明实际加速和回收期的系统贡献。4 月 28 日交强制 AD 附录，7 月 1 日通知。 |
| [NeurIPS 2027](https://neurips.cc/Conferences/FutureMeetings) | 尚未查到官方主会截稿日 | 若 RL 效果成立，首选。[2026 年](https://neurips.cc/Conferences/2026/Dates) 5 月 4 / 6 日只供排期参考。 |
| [ICSE 2028](https://conf.researchr.org/track/icse-2028/icse-2028-papers) | 2027 年 6 月 23 / 30 日 | 若主要证据来自真实缺陷、可复现性和测试成本，适合改写为软件工程论文。10 月 22 日通知，会议年份是 2028。 |

若目标是 2027 年 6 月底前拿到录用，当前计划高风险。若目标是上半年正式开会，上述目标均不满足。选定投稿方向时须考虑审稿期重叠，不能假定等 NeurIPS 结果再投当年 6 月的 ICSE。

## 附录　离线复算

在本仓库根目录用 Python 3 运行下列代码。只读取已提交的输入和计时记录，不导入模型、运行首稿或访问 NPU。奖励公式只适用于本批已通过验证的首稿。门槛直接沿用 T2a 原记录。

```python
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv
import json
import math

root = Path("transfer-t2a-20261203T092701Z")

def read(name):
    return json.loads((root / name).read_text(encoding="utf-8"))

summary = read("paired_table.json")
sessions = [read(f"drafts/session{i}.json")["tasks"] for i in (1, 2)]
pairs = defaultdict(list)
for row in read("jobs/requests.json"):
    pairs[row["task"], row["arm"]].append(row)

counts = Counter()
saturated = 0
for (task, arm), pair in sorted(pairs.items()):
    a, b = sorted(pair, key=lambda r: r["id"])
    assert a["payload"]["messages"] == b["payload"]["messages"]
    ids = [a["id"], b["id"]]
    speeds = []
    for job in ids:
        data = read(f"jobs/{job}/evaluation.json")
        assert data["status"] == "completed" and data["compiled"]
        assert data["correctness"] and not data["decoy_kernel"]
        assert not (data.get("metadata") or {}).get("case_summary")
        speeds.append(data["speedup"])
    scores = [round(0.70 + 0.30 * min(v / 1.2, 1), 4) for v in speeds]
    saturated += sum(v >= 1.2 for v in speeds)
    ds = []
    for s in sessions:
        times = s[task]["samples_us"]
        ds.append(math.log(median(times[ids[1]]) / median(times[ids[0]])))
    noise = summary["noise_method_e"][task]
    resolved = min(ds) > noise or max(ds) < -noise
    counts[scores[0] == scores[1], resolved] += 1
    if resolved:
        print(task, arm, speeds, "raw agrees", (speeds[0]-speeds[1])*ds[0] > 0)
print("pairs by (reward tied, E resolved)", counts, "saturated", saturated)
for t, row in summary["references"].items():
    print(t, "G", row["session_medians_us"])
    for s in sessions:
        print("E", {k: round(median(v), 2) for k, v in s[t]["samples_us"].items()
                    if k.startswith("ref:")})
p1 = Path("ascend-interaction-p1-20261203T030153Z-xfPWQO/p1/quartets.csv")
with p1.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
print("P1", Counter(x["classification"] for x in rows))
print("R single wins", Counter(float(x["discovery_d0"]) < 0 for x in rows
                               if x["family"] == "R" and x["classification"] == "same_direction"))
```
