import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
    X, W, B, OUT,
    M, K, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # acc[m, n] = sum_k X[m, k] * W[n, k]  (Linear: x @ W.T + b)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
        a = tl.load(a_ptrs)                 # (BLOCK_M, BLOCK_K) fp32
        w = tl.load(w_ptrs)                 # (BLOCK_K, BLOCK_N) fp32
        acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)

    b_ptrs = B + offs_n
    b = tl.load(b_ptrs)
    acc = acc + b[None, :]

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    e = tl.exp(-acc)
    y = acc / (1.0 + e)
    # expm1(y) = exp(y) - 1
    res = tl.exp(y) - 1.0

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features
        W = self.linear.weight
        B = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 8
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_linear_expm1_kernel[grid](
            x, W, B, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
