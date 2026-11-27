# PipeLink 思路在 Ascend Triton 上的最小验证与协作方案

版本：v0.1  
日期：2026-11-27  
状态：实验设计，尚未执行 NPU 性能验证  
适用对象：项目负责人、Ascend 算子开发、编译器开发、LLM/Agent 开发、评测人员

## 1. 项目目标与结论边界

构建一个**契约约束的 Ascend Triton 组件组合器**：复用已有高性能计算主体，由模型选择组件或生成局部 stage，组合为目标 kernel，并通过完整 kernel 的正确性与性能测量筛选结果。

首轮需要回答三个问题：

1. **性能可组合性**：组件组合后的 kernel，是否接近同算法、同分块的单体融合版本？
2. **组件可替换性**：替换一个 stage 时，能否保持其余 stage 的实现不变？
3. **生成有效性**：相同预算下，组件选择或局部生成，是否更容易得到正确且达到性能要求的实现？

首版采用源码层组合与整体编译；随后再评估 stage 独立编译、IR/对象链接和资源重定位。

| 实现层次 | 技术内容 | 可以支持的结论 |
|---|---|---|
| L1：首版 demo | stage 源码/模板 + 契约 → 组合 → 整体编译 | NPU 上组件组合能否保住性能，能否帮助搜索与生成 |
| L2：后续后端 | stage 独立编译为 IR/对象 → 契约检查、资源绑定、链接优化 | 独立编译与交付、链接时重定位及优化是否成立 |

**L1 成功不能表述为完成了 PipeLink 在 NPU 上的二进制链接移植。** 相比多 kernel 更快，只能首先说明融合有效；还需要单体对照和组件替换实验，才能说明组件机制有效。

契约用于约束声明的接口和支持范围，不自动证明任意 stage 的数学正确性。性能也必须通过组合后的真实执行验证，不能由小算子单独的性能保证推导出来。

## 2. 与 PipeLink 的关系

PipeLink 将 kernel 内的加载、计算主循环、epilogue 等阶段分别打包，通过契约检查、资源协调、数据交接生成和 LTO，组成单个融合 kernel。现有性能结果来自 NVIDIA Hopper/Blackwell，不能直接推断 Ascend 的结果。[S1][S2]

本项目优先借鉴：

- stage 接口和实现分离；
- 对 shape、dtype、布局、归约与同步范围进行契约检查；
- 将组合与局部替换变成明确的搜索动作；
- 使用同源码整体编译对照，测量组件边界的额外成本。

Ascend 的执行域、存储层级和同步机制需要独立适配。首版不把 warp、TMEM、mbarrier 等 NVIDIA 概念机械映射到 NPU。

## 3. 首版范围与假设

### 3.1 固定范围

- 单卡、forward、连续内存布局。
- 首轮 FP16，后续增加 BF16。
- 固定一套 NPU、CANN、torch、torch-npu、Triton-Ascend 环境。
- 先支持顺序 stage 和 tile 内的数据交接。
- 全部候选在完整 kernel 层面验证，失败或超时候选保留记录。
- 使用离线枚举和 inference-time search，暂不开展 RL 训练。

### 3.2 待实验确认的假设

| ID | 假设 | 对应证据 |
|---|---|---|
| H1 | 源码组件边界经整体编译后，额外开销很小 | B3 与 B2 的配对测量和编译产物比较 |
| H2 | 合法组合减少中间 GM 访问和 launch | B3 与 B1 的设备延迟、launch、workspace 和 profile |
| H3 | 组件可以独立替换 | 至少两类 stage 替换，其他 stage 源码 hash 不变 |
| H4 | 局部生成降低搜索成本 | G0/G1/G2 在相同预算下的达标率和达标时间 |
| H5 | 当前工具链能够支撑独立编译与后续链接 | 单独的后端能力探针，不能由 H1 推出 |

## 4. 两个实验算子族

### 4.1 A：Residual RMSNorm，快速打通 Vector 路径

固定语义：

```text
u = x + residual
r = rsqrt(mean(u.float() ** 2, axis=-1) + eps)
y = cast_out(u.float() * r * weight.float())
```

首版仅输出 y，eps 固定为 1e-6。后续扩展 residual 输出或额外 scale 时，必须作为单独目标登记，全部对照保持相同输出语义。

拆分为：`load/add → square/reduce → rsqrt/normalize → weight/cast/store`。

首轮 shape：`M ∈ {1, 32, 512}`，`N ∈ {1024, 4096, 8192}`，共 9 组。

留出 shape：`(7,1536)`、`(127,3072)`、`(513,4097)`，用于检验边界、mask 和未参与调优的规模。明确支持范围后再判断越界 shape；不要求首版支持无限长归约。

该算子验证归约与逐元素组件的复用，以及 tile 内中间值是否避免不必要的 GM 往返。

### 4.2 B：GEMM + bias + activation，验证 Cube–Vector 路径

固定语义：`Y = cast_out(activation(A @ B + bias))`，矩阵为 A[M,K]、B[K,N]，bias[N]；FP32 累加，第一次输出转换在 epilogue 末尾。

拆分为：`GEMM mainloop → bias → activation → cast/store`。

按顺序增加三个目标：

1. bias + ReLU；
2. bias + SiLU；
3. bias + activation + residual，residual[M,N] 在 activation 后相加。

| Case ID | M | N | K | 用途 |
|---|---:|---:|---:|---|
| gemm_01 | 32 | 1024 | 1024 | 小 M |
| gemm_02 | 128 | 1024 | 4096 | 长 K |
| gemm_03 | 256 | 4096 | 1024 | 较宽输出 |
| gemm_04 | 1024 | 1024 | 1024 | 常规方阵 |
| gemm_05 | 1024 | 4096 | 4096 | 较大计算量 |
| gemm_06 | 65 | 1000 | 257 | 非整 tile 边界 |

留出 shape：`(17,768,1024)`、`(384,2048,1536)`、`(129,1025,513)`。

第一轮固定一个可用的 GEMM 主体，仅比较 epilogue 的组合方式；第二轮再开放共同 tile 搜索。不同组别不得因不同 GEMM 主体而混淆组件边界开销。

官方 Ascend Triton 指南推荐从稳定的 `tl.dot` 主体接 Vector 后处理开始，并指出大 accumulator 的后处理可能需要切片以控制 UB 使用。[S5]

SwiGLU 放在后续扩展：需要先明确 gate/up 配对与输出布局，不纳入一周首版的必选验收。

## 5. 最小系统设计与模块接口

```text
目标算子 DAG
  → stage 选择/局部生成
  → 契约检查
  → 共同 tile 与融合边界选择
  → Triton kernel 生成
  → 编译、正确性、设备计时
  → 记录候选与最优组合
```

建议在后续独立目录中实现以下结构；本报告不表示这些模块已经存在：

```text
experiments/pipelink_ascend/
  stages/          # Triton helper 或受控代码模板
  contracts/       # stage manifest、目标 DAG 和 schema
  targets/         # 目标语义、输入和参考实现
  compose.py       # 检查与 kernel 生成
  search.py        # 枚举与模型搜索
  evaluate.py      # 统一评测入口
  configs/         # 环境、shape、精度、预算清单
  results/         # 候选记录及汇总，不提交大型 profile 文件
```

### 5.1 Stage 契约 v0

| 字段 | 含义 | 首版检查 |
|---|---|---|
| stage_id / version / source_hash | 组件身份与版本 | 必须可追溯 |
| inputs / outputs | shape、dtype、累加精度 | 接口一致或存在已支持的显式转换 |
| tile / layout / strides | tile 几何与数据布局 | 初期仅同布局直接连接 |
| reduction_axis / completion | 归约轴及完成状态 | epilogue 不能消费未完成的 K 归约 |
| scope / execution_domain | program/tile 范围，Vector/Cube/CV | 不隐含跨 program 同步 |
| storage / lifetime | 逻辑 tensor/显式 workspace，值有效期 | 拒绝非法生命周期与缓冲复用 |
| side_effects / aliasing | 写入、别名和原地操作 | 首版优先无别名 |
| synchronization | 同步要求及由谁完成 | 超出支持能力时拒绝组合 |
| resource_estimate | 临时存储估计 | 只做预筛，编译结果负责确认 |
| supported_targets | 芯片、工具链、dtype/shape 范围 | 不支持时返回明确原因 |

L1 中的逻辑 tensor 不承诺其实际物理位置；UB/L1/L0 分配通常仍由编译器决定。明确区分估计值与编译报告/实际 profile，避免宣称已经完成物理资源分配。

示例接缝：GEMM 输出 `FP32[BM,BN]` accumulator，声明该 tile 的 K 归约已完成，bias/activation 消费后统一 store。计算 stage 不包含独立 host launch；load/store 由明确的边界 stage 负责。

### 5.2 建议接口

以下为接口草案，各方先围绕这些输入输出协作，具体类型可以在实现启动时冻结。

```python
validate(plan, target_spec, device_caps) -> ValidationResult
compose(plan, stage_registry) -> GeneratedArtifact
evaluate(artifact, case_spec, benchmark_config) -> EvaluationResult
search(target_spec, registry, budget, evaluator) -> SearchResult
```

- `ValidationResult`：通过与否、诊断代码、stage/edge 定位、拒绝原因。
- `GeneratedArtifact`：代码路径、代码 hash、plan hash、stage 版本、编译配置。
- `EvaluationResult`：编译、正确性、计时、资源信息及原始日志路径。
- `SearchResult`：预算消耗、全部候选记录、验证通过的最优候选。

首版诊断建议：`E_DTYPE`、`E_LAYOUT`、`E_TILE`、`E_REDUCTION_SCOPE`、`E_SYNC_UNSUPPORTED`、`E_ALIAS`、`E_TARGET`。这些是本项目拟定的代码，不是 PipeLink 原有 API。

## 6. 性能对照矩阵

| 组别 | 实现 | 目的 |
|---|---|---|
| B0 | PyTorch / 可用厂商实现，分别记录 | 判断应用竞争力 |
| B1 | 相同计算拆成多个 Triton kernel，中间写 GM | 测量融合收益 |
| B2 | 同算法、同 tile、同精度的单体融合实现 | 隔离组件边界成本 |
| B3 | 契约驱动的组件组合实现 | 项目方案 |
| B4，可选 | 额外调优的手写融合实现 | 衡量优化空间 |

B2 与 B3 使用相同数学操作、舍入点、分块、编译选项和边界处理，尽可能只改变组件边界与生成方式。保留生成代码和 IR，便于判断是否被编译器等价消除。PipeLink 的同源码整体编译对照可作为方法参考。[S3]

B1 的中间存储精度必须保持相同语义；例如 FP32 accumulator 在 B1 中也应以 FP32 交接，不能提前转换成 FP16 后仍声称只有融合边界不同。厂商 B0 若采用不同数值路径，应单独注明。

指标定义：

```text
fusion_speedup = latency(B1) / latency(B3)
composition_overhead = latency(B3) / latency(B2) - 1
application_speedup = latency(B0) / latency(B3)
```

除延迟外，至少抽取代表性案例检查 launch 数、workspace、中间结果 GM 搬运、临时存储和 Cube/Vector/搬运时间。源码中少了 store 不等于实际执行没有额外搬运。

## 7. 生成与搜索实验

### 7.1 三种生成方式

| 组别 | 模型输出 | 回答的问题 |
|---|---|---|
| G0 | 完整 Ascend Triton kernel | 直接生成基线 |
| G1 | stage ID、DAG 连接和配置 | 结构化组合搜索是否更有效 |
| G2 | 满足契约的缺失 stage，其余主体固定 | 局部生成是否更有效 |

先采用 G2 固定 GEMM 主体、生成 epilogue 的设置。三组使用相同目标与精度标准；记录各组可见的库、示例和工具。G1/G2 拥有高性能组件是方法的一部分，但不能因此宣称收益完全来自模型推理能力。

对 G2 隐藏所需 activation stage，避免实际退化为从库里选择已有答案。未参与搜索的 shape 不用于候选选择、配置调优或提示词修正。

### 7.2 初始预算

- 选 6 个任务：2 个 RMSNorm 变体、4 个 GEMM epilogue 变体，语义在运行前冻结。
- 每任务每方法 10 次候选，3 个随机种子，总计最多 540 个候选。
- 先执行单任务、单种子的 smoke，再估算完整实验时间。
- 方法对比使用同一模型版本和统一计费/记录口径。
- 同时设置固定候选次数实验和固定总耗时实验；总耗时上限根据 smoke 结果统一冻结。
- 编译、契约拒绝、验证失败和超时都计入候选预算，单独记录各阶段成本。
- 组件准备和预编译成本单独披露；同时报告可复用阶段之后的在线成本。

主要指标：编译通过率、正确率、首次达标时间、预算内最佳设备延迟、模型 token、编译及评测耗时、留出 shape 正确率和性能。

`fast_p` 定义为：目标任务中，在给定预算内得到全部指定正确性测试通过、且相对预先指定 B0 基线加速比严格大于 p 的任务比例。报告 `fast_1.0` 和 `fast_1.1`，并写明 B0 的具体实现。试验失败的任务进入分母；不能只统计成功样本。

任务定义是固定 shape，还是支持多个 shape 的算子，由清单事先声明。多 shape 任务应同时报告逐 shape 结果、几何平均加速和最大退化，不能仅以平均值掩盖个别错误或严重退化。

## 8. 正确性和性能测量协议

### 8.1 正确性

- 根据固定语义使用高精度参考，明确允许的累加精度、输出 dtype 和舍入位置。
- 使用固定种子的随机输入，以及零值、正负极值、较小范数、非整 tile 等针对性输入。
- NaN/Inf 是否属于支持范围，必须先登记；属于范围时验证相应语义。
- 每个算子及 dtype 的 atol/rtol 由数值负责人在试验前冻结；报告最大绝对/相对误差，并处理接近零值的相对误差解释。
- 对 dtype、layout、归约范围和同步要求不匹配的组合设置负例，验证其被拒绝及诊断位置。
- 不通过正确性的候选不进入性能最优选择，也不计为性能达标。

### 8.2 计时

1. 记录芯片型号、设备 ID、驱动、CANN、torch、torch-npu、Triton-Ascend 版本及源码 commit。
2. 在空闲设备执行，记录可获取的频率、温度及其他负载信息。
3. 显式编译并预热，首次编译不进入稳态设备延迟；冷编译与缓存命中耗时单列。
4. 使用当前 NPU 环境验证可用的设备计时方式，完成必要同步。微秒级目标采用批量重复或可靠的设备测量，不能只用 Python 墙钟。
5. B1/B2/B3 交错执行，初始采用 5 个独立测量批次；批次内重复次数由 smoke 确定并冻结。
6. 报告配对加速比、中位数及波动范围。差异被测量噪声覆盖时，结论写为“未发现显著额外开销”，不宣称精确零开销。
7. 分开报告主机端到端调用耗时、设备执行延迟和搜索总耗时。
8. profile 采集与主要性能计时分开，避免分析工具改变主结果。

统一结果记录至少包含：

```text
experiment_id, task_id, case_id, group, seed, candidate_id
env_id, source_hash, plan_hash, stage_versions, compile_options
compile_ok, correctness_ok, error_type, error_message, correctness_case_count
max_abs_error, max_rel_error, tolerance_spec
device_latency_us, latency_samples_path, host_latency_us
compile_time_s, verification_time_s, search_elapsed_s, model_tokens
launch_count, workspace_bytes, resource_report_path, profile_path
reference_group, reference_latency_us, speedup, artifact_path
```

无法获取的字段写 null 并解释原因，不能用 0 代替未知资源占用或未知延迟。超时执行必须可清理，并在确认设备恢复正常后再测下一个候选。

## 9. 小规模搜索与消融

先限制每个目标不超过约 24 个候选组合；实际合法分块根据芯片、主体和工具链确定，不照搬 GPU 的调优参数。

建议消融：

| 实验 | 固定项 | 变化项 | 用途 |
|---|---|---|---|
| A1 | 全部计算与 tile | 单体 / 组件化表达 | 隔离组件成本 |
| A2 | GEMM 主体 | ReLU / SiLU / residual epilogue | 验证复用和局部替换 |
| A3 | 数学语义 | 直接交接 / 支持的显式适配 | 判断接缝转换成本 |
| A4 | 候选空间 | 契约预筛开启 / 关闭 | 正确候选不变时比较失败编译和总耗时 |
| A5 | 任务与预算 | G0 / G1 / G2 | 判断生成收益 |

A4 关闭预筛时仍在隔离评测环境运行，保留运行超时机制；不要求为了消融而执行已知可能导致设备挂起的同步错误候选。

共同 tile、临时存储峰值、流水深度、数据交接方式都是整体决策。首版不采用“每个 stage 独立选最快配置后直接拼接”的策略。

## 10. 协作分工与交付边界

以下是建议角色，可由同一人兼任；尚未指派负责人，也未向外部人员发送任务。

| 角色 | 主要职责 | 首个交付 | 下游依赖 |
|---|---|---|---|
| 项目负责人 | 冻结范围、资源、成功标准及任务定义 | 实验清单和负责人表 | 全体 |
| 算子开发 A | RMSNorm 主体、stage、单体/分离基线 | A 的 B1/B2 和契约 | 组合器、评测 |
| 算子开发 B | GEMM 主体及 CV epilogue | B 的 B1/B2 和契约 | 组合器、生成实验 |
| 组合器开发 | schema、校验、生成、候选缓存 | validate/compose 接口和 B3 | 搜索 |
| 编译器支持 | IR 导出、资源报告、独立链接能力探针 | 环境能力表和探针结论 | L2 决策 |
| Agent/LLM 开发 | G0/G1/G2 提示、预算、轨迹记录 | 可复现实验入口 | 生成评测 |
| 评测负责人 | 参考语义、数值门槛、计时和汇总 | evaluator 和结果 schema | 全体 |

协作约定：

- 先冻结 target spec、contract schema 和 result schema，再分别实现。
- stage 变更更新版本与 hash；变更数学语义时建立新 target。
- 所有运行关联代码 commit、环境 ID、任务清单版本和配置 hash。
- 搜索人员不使用留出 shape 的结果回调参数；若使用，应重新建立留出集合。
- 代码、计划、评测结果分别追踪，任何结论必须能定位到原始产物。
- 模型或人工修改提示、stage、配置后，标记新的实验版本，不覆盖历史结果。

可复用当前仓库的入口：

- [Ascend Triton 任务配置](../examples/ascend_triton/task_config_claude_code.yaml)：参考现有 sandbox 与验证流程，实际环境需重新确认。
- [评估指标与奖励处理](../uni_agent/tasks/kernel_bench/reward.py)：复用指标归一化思路。该文件包含训练的部分得分逻辑，不能直接作为本研究“全部正确后才达标”的判据。

## 11. 一周里程碑与任务看板

时间是具备可用环境与设备后的工作量估计，不代表工具链适配一定能在一周内完成。下面各项可由不同角色并行开展，具体执行者自行认领。

| 时间 | 必须完成 | 验收产物 |
|---|---|---|
| 第 1 天 | 环境固定、计时 smoke、语义/schema 冻结、独立链接能力探针启动 | env.json、targets、schemas、基线样例 |
| 第 2–3 天 | RMSNorm B1/B2/B3、契约负例、组件替换 | 9 组主 shape 结果和错误诊断 |
| 第 4–5 天 | GEMM ReLU/SiLU epilogue、CV profile、tile 小搜索 | 6 组主 shape 对照、接缝资源分析 |
| 第 6–7 天 | G0/G1/G2 smoke 后扩展、留出验证、汇总 | 性能表、生成效率表、结论与后续决策 |

| ID | 任务 | 依赖 | 负责人 | 状态 |
|---|---|---|---|---|
| T01 | 冻结硬件与工具链版本、设备时间窗口 | 无 | 待认领 | 待开始 |
| T02 | 冻结 target spec、精度与 shape 清单 | T01 | 待认领 | 待开始 |
| T03 | evaluator、结果 schema 与计时 smoke | T01、T02 | 待认领 | 待开始 |
| T04 | RMSNorm stage 与 B1/B2 | T02 | 待认领 | 待开始 |
| T05 | GEMM stage 与 B1/B2 | T02 | 待认领 | 待开始 |
| T06 | 契约校验和组合器 | T02 | 待认领 | 待开始 |
| T07 | B3 性能与替换实验 | T03–T06 | 待认领 | 待开始 |
| T08 | G0/G1/G2 实验入口与预算记录 | T02、T03、T06 | 待认领 | 待开始 |
| T09 | 生成实验和留出验证 | T07、T08 | 待认领 | 待开始 |
| T10 | 独立编译/链接能力探针 | T01 | 待认领 | 待开始 |
| T11 | 结果汇总与继续/调整决策 | T07、T09、T10 | 待认领 | 待开始 |

## 12. 验收标准与决策规则

以下为建议的 pilot 门槛，应在正式测量前冻结；均不是已经取得的结果。

| 维度 | 建议门槛 | 未满足时的处理 |
|---|---|---|
| 正确性 | 声明支持的测试全部通过；非法契约负例按预期拒绝 | 修正数值/范围/契约后重新验证 |
| 组件开销 | 至少 80% 主测试配置的 B3/B2 ≤ 1.05，并报告最差退化与测量波动 | 定位布局、搬运、资源或编译差异 |
| 融合收益 | 至少两个不同规模的代表配置稳定达到 B1/B3 ≥ 1.1，并有 profile 证据 | 检查是否存在足够可消除的边界成本 |
| 可替换性 | 至少两类 stage 替换成功，其余 stage 的源码 hash 不变 | 调整接口和隐式依赖 |
| 生成价值 | 相同预算下达标率或首次达标时间持续改善，报告逐任务与跨种子波动 | 判断是否应扩大样本或调整 stage 粒度 |

生成 pilot 样本较小，改善仅作为继续投入的信号；不能仅凭几个任务宣称统计显著或广泛有效。

结果解释：

| 观察结果 | 支持的结论 | 下一步 |
|---|---|---|
| B3 快于 B1，但明显慢于 B2 | 融合有效，组件边界实现尚有问题 | 优先改接缝与布局 |
| B3 接近 B2，但慢于 B0 | 组合机制可行，组件主体或调优仍弱 | 加强主体与共同 schedule |
| B3 接近 B2，且 G2 优于 G0 | 支持组件化保性能并帮助局部生成 | 扩大目标与留出测试 |
| G1 有效、G2 无改善 | 支持库组件搜索，尚未证明局部生成优势 | 检查生成任务和契约表达 |
| L1 成功、独立链接探针失败 | 支持源码组件组合 | 独立评估 L2 成本，不宣称完整移植 |

## 13. 独立编译与链接能力探针

该项第 1 天启动，与 L1 开发分开推进：

1. 确认当前 Triton-Ascend 编译路径可导出的 IR、符号和缓存产物。
2. 尝试分别保存 producer/consumer 的中间表示，再重组为一个入口，检查是否仍有内联、常量传播等优化能力。
3. 区分“组件 IR 可复用”和“后端已经生成独立机器对象且支持链接”；前者不等于后者。
4. 检查布局、存储分配、同步及目标信息是否在拆分前后丢失或过早固化。
5. 输出 `支持 / 需修改编译器 / 暂不支持`、最小复现、缺失接口及工作量估计。

后续真正的 channel/ring 还需要描述 ready/release、缓冲区复用和流水深度，并保证与 NPU 后端同步语义一致；可参考 PipeLink 的协议设计，但不能直接复用其 CUDA 指令实现。[S4]

## 14. 最终共享交付物

- [ ] 可复现运行说明、环境与版本清单。
- [ ] target spec、stage 契约、输入和精度清单。
- [ ] B0/B1/B2/B3 实现及代码/plan/stage hash。
- [ ] 主 shape 和留出 shape 的正确性结果。
- [ ] 延迟、融合收益、组件开销及波动表。
- [ ] stage 独立替换记录和非法组合诊断。
- [ ] 代表案例的资源报告与 profile。
- [ ] G0/G1/G2 的完整轨迹、预算和效率对照。
- [ ] 独立编译/链接能力探针结论。
- [ ] 对 H1–H5 逐项给出支持、未支持或证据不足的判断。

结果表模板：

| Target / shape / dtype | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2−1 | 正确性 | 波动/备注 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 待实验 | — | — | — | — | — | — | — | — |

| 方法 | 任务数 | 候选数 | 编译通过率 | 正确率 | fast_1.0 | fast_1.1 | 首次达标时间 | 总成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 / G1 / G2，分别填写 | — | — | — | — | — | — | — | — |

## 15. 参考资料

- [S1：PipeLink 项目与说明](https://github.com/PKU-DAIR/PipeLink)
- [S2：PipeLink: Contract-Guided Linking of GPU Kernel Components](https://arxiv.org/abs/2610.37200)
- [S3：PipeLink T1，同源码整体编译对照](https://github.com/PKU-DAIR/PipeLink/blob/main/docs/tutorials/T1-hello-callable.md)
- [S4：PipeLink T2，channel/ring 协议](https://github.com/PKU-DAIR/PipeLink/blob/main/docs/tutorials/T2-ring-pipeline.md)
- [S5：Ascend Triton CV 融合开发指南](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/programming_guide/cv_fusion_operator.md)
- [S6：Ascend Triton 编译后端源码](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/backend/compiler.py)

上述分支链接可能更新。实际实施时应记录访问和使用的源码 commit，使技术依据与实验环境保持一致。
