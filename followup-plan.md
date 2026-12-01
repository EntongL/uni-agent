**目前的实验里，还没有真正用上 PipeLink 的链接机制。** 你指出得对：我之前的计划把“借鉴 PipeLink 的源码组件化”作为第一步，刚才又把后续重点转向生成效率，偏离了你要验证的核心问题。抱歉，这里需要纠正。

现有实现与 PipeLink 的区别是：

| 环节 | 当前实验 | PipeLink |
|---|---|---|
| 组件保存 | Python 中的 stage 源码字符串 | 独立打包的组件，包含 LTO IR 和 manifest |
| 组合方式 | 拼接源码，整体编译 | 检查组件契约，绑定资源、生成接缝，再链接 |
| 替换组件 | 修改 stage 后重新编译整个 kernel | 复用已有组件包，替换并重新链接 |
| 硬件路径 | Triton-Ascend | 官方公开路径依赖 CUDA、nvJitLink 和受支持的 NVIDIA GPU |

这是 [PipeLink 官方说明](https://github.com/PKU-DAIR/PipeLink)与本地 [`compose.py`](/D:/codes/uni-agent-dsl-demo/experiments/pipelink_ascend/compose.py:1)、[`compose_gemm.py`](/D:/codes/uni-agent-dsl-demo/experiments/pipelink_ascend/compose_gemm.py:1)的直接区别。

因此，**现有结果证明的是“这些算子适合融合，并且源码组件化基本不损失性能”，还没有回答“PipeLink 能否用于 Ascend，以及链接后的效果如何”。** 已测到的 1.94×、1.43× 是融合收益，不能归为 PipeLink 收益。

下一步应回到原计划第 13 节的**独立编译与链接能力探针**，先验证接入路径，而不是继续扩大源码组合或 LLM 实验。

**第一步：用最小 Vector 例子打通独立组件链路。**

先做 `load → scale → store`，要求：

1. caller、scale 分别编译并保存为独立产物。
2. 组合时只能读取产物与接口描述，不能重新读取 scale 源码。
3. 解析组件间调用，生成一个能在 NPU 上执行的 kernel。
4. 换一个 scale 组件时，caller 的已有产物保持不变。

这对应 [PipeLink 的 callable 示例](https://github.com/PKU-DAIR/PipeLink/blob/main/docs/tutorials/T1-hello-callable.md)。在当前 Ascend 工具链上，需要实际确认哪些 IR 能保存、独立函数能否保留、在哪一层可以合并及继续优化。**目前不能预设这些能力已经存在。**

探针应给出明确结论：

- 可以直接实现；
- 需要修改 Triton-Ascend／后端编译流程；
- 当前工具链缺少必要接口，暂时无法实现。

如果只能合并独立 IR 后统一后端编译，就准确称为“IR 组件组合”；如果接入了 PipeLink 的契约与链接流程并实现 Ascend 后端，再称为“PipeLink Ascend 适配”。这两种结果都值得记录，但含义不同。

**第二步：打通后，把 GEMM 主体和 epilogue 真正分包。**

用现有 GEMM 作为对照，让一个已编译主体分别接 ReLU、SiLU；验证主体产物复用、契约拒绝和 Cube–Vector 数据交接。这里才会触及当前源码拼接没有检验的布局、资源、同步与接缝问题。

**第三步：重新测“链接效果”。**

保留当前 B1/B2/B3，新增独立组件链接组 B-link：

| 比较 | 回答的问题 |
|---|---|
| B-link 对 B2 单体融合 | 独立打包与链接引入多少执行开销？ |
| B-link 对 B3 源码组合 | 链接能否达到整体编译的效果？ |
| B-link 对 B1 多 kernel | 实际保留多少融合收益？ |
| 更换 epilogue 后的构建过程 | 是否真的复用主体，节省多少构建时间？ |

除了延迟，还要保存组件产物 hash、链接日志、资源报告和代表性 profile。PipeLink 的价值可以体现为**组件独立交付和复用，同时保住融合性能**，不必要求它比同代码单体融合更快。

所以，当前最优先的任务是：**完成一个不读取组件源码的 Ascend 独立组件组合／链接最小例子，并明确它与原版 PipeLink 的接入关系。** 这个探针通过后，现有 Vec 和 GEMM 结果就能作为很有用的性能对照；探针失败，也能具体回答你最关心的“为什么当前场景还用不上、要改哪里”。