import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K) with out = x @ W^T ; W[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    # True fp32 elementwise FMA accumulation (not the NPU matmul unit), matching
    # the fp32 golden.  A small BK keeps the tl.sum product tensor small.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs).to(tl.float32)
        b = tl.load(w_ptrs).to(tl.float32)
        prod = a[:, :, None] * b[None, :, :]
        acc += tl.sum(prod, axis=1)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n).to(tl.float32)
    acc += bias[None, :]

    # tanh then gelu epilogue (computed in fp32)
    tanh_val = tl.math.tanh(acc)
    gelu_val = 0.5 * tanh_val * (1.0 + tl.math.erf(tanh_val / 1.4142135623730951))

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, gelu_val)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        # Full fp32 everywhere: promote the input and force a float32 output
        # tensor so the result is not quantized to the NPU default dtype.
        x = x.float().contiguous()
        w = self.linear.weight.float()
        b = self.linear.bias.float()
        M, K = x.shape
        N = w.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = 16
        BN = 16
        BK = 8
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_gelu_kernel[grid](
            x, w, b, y, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y
