# L1：Residual RMSNorm 源码组合

这是 PipeLink 思路在 Ascend Triton 上的第一层实验：stage 源码按契约拼进一个 kernel，再整体编译。它不证明 NPU 上已经能做二进制链接。

固定语义是 `y = cast_fp16((x + residual) * rsqrt(mean_square + 1e-6) * weight)`，累加用 FP32，只在最后一次转换输出。分块 `BLOCK_N=1024` 在测量前冻结。

| 组别 | 实现 |
|---|---|
| B0 | NPU 上的 PyTorch eager，FP32 累加后转 FP16 |
| B1 | 四次 Triton launch，`u` / `mean` / `r` 以 FP32 写入 GM |
| B2 | 同一个算式写成一个 kernel |
| B3 | 契约检查通过后，把 stage 函数拼进一个 kernel |

## 运行

使用已装好 `torch`、`torch_npu` 和 `triton_ascend` 的环境，并只暴露一张卡：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
/SharePath/lientong/venv/bin/python experiments/pipelink_ascend/run_l1_rmsnorm.py
```

工作目录是 `codes/uni_agent_br_dsl_demo`。脚本会写：

- `experiments/pipelink_ascend/results/env.json`
- `experiments/pipelink_ascend/results/l1_rmsnorm.json`
- `experiments/pipelink_ascend/results/l1_rmsnorm_summary.md`
- `experiments/pipelink_ascend/results/generated/rmsnorm_b3.py`

主 shape 是 `M ∈ {1, 32, 512}`、`N ∈ {1024, 4096, 8192}`。留出 shape `(7,1536)`、`(127,3072)`、`(513,4097)` 不参与选 tile 和容差。容差和计时方式在 `configs/l1_rmsnorm.json`。设备时间用 NPU graph 回放，避免主机逐次下发把不同规模测成同一个数。

## GEMM + bias + ReLU

同一套源码组合接到 Cube GEMM 上。第一轮只冻结一个主体，tile 是 `128×128×64`，epilogue 是 bias 和 ReLU。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
/SharePath/lientong/venv/bin/python experiments/pipelink_ascend/run_l1_gemm_relu.py
```

结果在 `experiments/pipelink_ascend/results/l1_gemm_relu_summary.md`。
