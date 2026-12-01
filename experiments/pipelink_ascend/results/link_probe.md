# 独立组件链接探针

这是 followup 的三步探针，不是 L1 源码拼接的重复。组合进程只读 caller 和 scale/activation 的 TTIR 产物与 manifest。组件 Python 源码在链接进程里被 audit hook 禁止打开。

跑法：

```bash
bash experiments/pipelink_ascend/run_link_probe.sh
```

工作目录是 `codes/uni_agent_br_dsl_demo`。

## 工具链里实际有什么

- 编译器：`/SharePath/lientong/venv/lib/python3.12/site-packages/triton/backends/ascend/bishengir/bin/bishengir-compile`。
- `--save-linked-ir`：False。当前帮助里没有这条 PipeLink/LTO 式的保存链接 IR 选项。
- 新版 bishengir 不再产出 `kernel_reloc.o`：True。`--enable-bin-relocation` 仍出现在帮助里，但 Triton 的 A2/A3 路径已经不走可重定位对象。
- `--link-aicore-bitcode` 存在，用途是链入 libdevice 这类 AICore bitcode，不是用户组件。
- `--inject-ir-from-file` 存在，说明文字是调试用的函数替换，发生在一次 bishengir 编译内部，不是独立的组件链接器。
- `noinline=True` 且参数是 tile：`Function scale_noinline is marked noinline, but was called with non-scalar argument x:fp16[constexpr[128]]`。Triton 前端拒绝非标量参数，不能把 tile 交换的 stage 收成可单独链接的 device 函数。
- 只含 private scale 函数的模块直接交给 `bishengir-compile`：returncode 1。报错是 `Dialect 'tt' not found`，也就是这条命令没有带上 Triton 注册 dialect 的参数，解析阶段就停了。它说明不了“private 函数能不能单独变成对象”，只说明 bishengir 命令行不是拿来装用户组件的入口。
- 把两个已经生成的 npubin 再交给 bishengir：ok=False，returncode 1。原文是 `Too many positional arguments specified! Can specify at most 1 positional arguments`。命令行一次只收一个输入，没有把两个用户产物链到一起的位置参数。

## 第一步：Vector 上不回读源码的组合

caller 和 scale 分开做前端，各存一份 `tt.func`。链接时把 scale 的符号改成 caller manifest 里的 `component_scale`，拼进同一个 module，再跑 Triton 的 inliner 和 Ascend 后端。这一步会重新做整模块后端编译。

- 链接进程打开组件源码：False。
- `caller_vec.ttirfunc` 在接 mul、再接 add 之后的 hash 保持不变：True。三次 hash 都是 `c5d3d95b7efb3685a2226823763c21aba67f265ac6d40f6e77d7799a2a677a99`。
- 链接前模块里的 `tt.call` 数：1。inliner 之后：0。
- 不跑 inliner、把带 `tt.call` 的 TTIR 直接送进后端：ok=False。

不内联时的报错：

```
loc("/SharePath/lientong/codes/uni_agent_br_dsl_demo/experiments/pipelink_ascend/results/link_artifacts/vec_mul.linked.ttir":25:34): error: failed to legalize unresolved materialization from ('memref<128xf16>') to 'tensor<128xf16>' that remained live after conversion
loc("/SharePath/lientong/codes/uni_agent_br_dsl_demo/experiments/pipelink_ascend/results/link_artifacts/vec_mul.linked.ttir":1:1): error: failed to apply Conversion Patterns
loc("/SharePath/lientong/codes/uni_agent_br_dsl_demo/experiments/pipelink_ascend/results/link_artifacts/vec_mul.linked.ttir":25:1): error: type of return operand 0 ('tensor<128xf32>') doesn't match function result type ('memref<128xf32>') in function @component_scale
```

契约负例：

| 检查 | 结果 | 诊断 |
|---|---|---|
| vec_block_64 | 拒绝 | E_TILE |
| gemm_grid_barrier | 拒绝 | E_SYNC_UNSUPPORTED |
| gemm_missing_completion | 拒绝 | E_REDUCTION_SCOPE |
| gemm_f16_activation | 拒绝 | E_REDUCTION_SCOPE, E_TILE |
| vec_accept | 放行 | pass |

正确性用 FP32 计算再转 FP16 做参考，atol=1e-3，rtol=1e-3。

| n | 组件 | max abs | max rel | 正确 |
|---:|---|---:|---:|---|
| 1000 | mul | 0 | 0 | pass |
| 4096 | mul | 0 | 0 | pass |
| 1048576 | mul | 0 | 0 | pass |
| 1000 | add | 0 | 0 | pass |
| 4096 | add | 0 | 0 | pass |

设备时间是 5 次测量的中位数。每次测量回放含 20 次调用的 NPU graph，再除以 20。B1 是两次 launch，中间结果以 FP32 写入 GM。B2 是手写融合。B3 是同一次源码编译里的函数调用。Blink 是产物拼接后再整体编译。

| n | B1 us | B2 us | B3 us | Blink us | B1/Blink | Blink/B2−1 |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 5.971 | 4.249 | 5.148 | 4.499 | 1.327 | +5.9% |
| 1048576 | 52.176 | 26.211 | 26.789 | 27.313 | 1.910 | +4.2% |

五次测量的范围：n=4096 时 B1 5.41–20.44、B2 4.03–11.82、B3 3.49–10.66、Blink 3.81–11.40，四组完全重叠，1 微秒量级的差距落在测量噪声里。n=1048576 时 B1 是 50.99–54.25，和 Blink 的 27.00–31.26 没有重叠，融合相对两次 launch 大约 1.91 倍。B2 是 25.04–28.37，Blink 的下沿 27.00 落在 B2 区间内；B3 是 25.95–35.26。Blink 比 B2 中位数高 4.2%，和 B3 的波动是同一量级，不能从这组数里分出“拼接比手写融合慢”。

换 scale 时的构建时间：

| 步骤 | 秒 | 是否重做 caller 产物 |
|---|---:|---|
| scale_mul 前端 | 2.402 | 否 |
| scale_add 前端 | 2.289 | 否 |
| caller 前端，只做一次 | 2.310 | 这就是那一次 |
| 文本链接 | 0.1570 | 否 |
| mul 的后端编译 | 0.215 | 整模块重编，且和本次运行前已经编过的同一份 IR 撞上缓存 |
| add 的后端编译 | 1.642 | 整模块重编，这是换组件后的实际后端耗时 |

mul 的 0.215 秒不能当成链接省下了后端。add 换成另一份产物之后，caller 文件没动，后端仍花了 1.64 秒。省下的是 caller 的前端，不是 bishengir。

## 第二步：GEMM 主体接 ReLU / SiLU

主体产物是 `caller_gemm.ttirfunc`，里面保留 K 循环、bias 和一次 `tt.call @component_activation`。ReLU 与 SiLU 各自是一份 private 函数产物。签名都是 `tensor<128x128xf32> -> tensor<128x128xf32>`。Cube 和 Vector 的存储、同步没有在链接时绑定。

- caller hash 在 ReLU 和 SiLU 两次链接之间不变：True。
- 链接没有打开 activation 源码：True。
- 文本链接成功：ReLU True，SiLU True。
- 同一份源码不经过 TTIR 落盘、直接 JIT 编译：成功。
- 把链接后的 TTIR 再送进后端：失败。

后端没有产出可执行 kernel。失败摘录：

```
[NOTE] Ub overflow detected; automatically set enable-code-motion to false and retrying compilation.
[NOTE] Ub overflow detected; automatically set enable-auto-multi-buffer to false and retrying compilation.
[NOTE] Due to Ub overflow, automatically set enable-code-motion to false, set enable-auto-multi-buffer to false; compilation still failed.
loc("/SharePath/lientong/codes/uni_agent_br_dsl_demo/experiments/pipelink_ascend/results/link_artifacts/gemm_relu.inlined.ttir":1:1): error: Failed to run BiShengHIR pipeline
loc("/SharePath/lientong/codes/uni_agent_br_dsl_demo/experiments/pipelink_ascend/results/link_artifacts/gemm_relu.inlined.ttir":2:3): error: ub overflow, requires 21004288 bits while 1572864 bits available! (possible reason: tiling basic block is too large or block number is more than what user expect due to multi-buffer feature is enabled and some ops need extra local buffer.)
[ERROR] Failed to run BiShengIR pipeline
```

直接 JIT 能过、落盘后的 TTIR 不能过。差别出在把 module 印成文本再读回来：向量 kernel 的文本还能编过，这个 128×128×64 的 Cube–Vector kernel 在 bishengir 里把 epilogue 铺开后超出 UB。链接步骤本身没有做资源分配，也没有地方可以把已经编好的 GEMM 主体接上另一份 epilogue 对象。


换 epilogue 的构建时间。后端一栏在失败时是这次失败编译花掉的时间。

| 步骤 | 秒 | caller 产物 |
|---|---:|---|
| caller 前端 | 2.296 | 只生成一次 |
| ReLU 前端 | 2.310 | 不改 caller |
| SiLU 前端 | 2.308 | 不改 caller |
| 两次文本链接 | 0.1613 | 不改 caller |
| ReLU 后端 | 0.597 | 整模块重编 |
| SiLU 后端 | — | 整模块重编 |

## 判断

Vector 上打通的是 **IR 组件组合**。caller 和 scale 分成两份 TTIR，链接进程只读产物和 manifest，没有打开组件源码，换 scale 不改 caller 的 hash。拼回去、跑过现有 inliner 和 bishengir 之后，NPU 结果和 FP32 参考一致。inliner 把 `tt.call` 消掉了，后端看到的仍是一个整模块。

GEMM 没有编过。同一份 `tl.dot` + activation 源码直接 JIT 可以在 128×128×64 上跑；把函数拆成 TTIR 产物、拼回文本再交给后端，bishengir 报 UB 溢出。所以 TTIR 文本还不是 Cube–Vector kernel 的可重编译交付格式。主体产物能复用的只是前端 IR，换 epilogue 仍然要整模块重编，而且这次重编失败了。

这不是 **PipeLink Ascend 适配**。`noinline` 不能传递 tile；private 函数不能单独编成可执行对象；两个 npubin 不能再链接。`--link-aicore-bitcode` 链的是 libdevice，`--inject-ir-from-file` 是一次编译内部的调试替换。

H5 的结论：**当前 Triton-Ascend 3.2.2 / bishengir 可以在 Vector 上做 TTIR 文本级组件拼接，再统一后端编译；不能把组件编译成机器对象后链接，也不能把已经编好的 GEMM 主体和另一份 epilogue 对象接起来。** 要变成 PipeLink 那种独立交付，需要设备函数 ABI（能传递 tile）、可往返的编译产物，以及链接时仍能做的内联和 CV 资源分配。这是编译器工作，不是再调一版 tile。

不跑 inliner 时，留下的 `tt.call` 过不了 ttadapter：`memref<128xf16>` 物化不成 `tensor<128xf16>`，`@component_scale` 的返回值类型和函数结果类型对不上。组件边界只存在于前端 IR；过了 `make_ttir` 就没了。

n=1048576 上 Blink 中位数 27.31 µs，B2 26.21 µs，两者区间重叠；相对 B1 的 52.18 µs 则没有重叠。所以拼回去再整体编译保住了融合，这个收益来自 inliner 之后的整模块，不是链接器保住了融合。n=4096 的四组区间全部重叠，不拿来下结论。

L1 已经说明源码组合相对手写融合没有明显额外延迟。这次补上的边界是：不回读源码的拼接只在 Vector 的 TTIR 文本上成立，Cube–Vector 在现有落盘格式上还不成立。下一步应针对设备函数 ABI 和 TTIR 往返，而不是把 L1 的融合 kernel 再调快。
