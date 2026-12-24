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
    # Compute the matmul at near-fp32 precision on hardware whose tensor cores
    # only offer fp16 / tf32 by splitting each operand into a high part plus a
    # residual low part (a ~11-bit + ~11-bit pair) and doing three fp16 dot
    # products:  A_hi*W_hi + A_hi*W_lo + A_lo*W_hi.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])          # (BM, BK) fp32
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None])          # (BK, BN) fp32
        a_hi = a.to(tl.float16)
        a_lo = (a - a_hi.to(tl.float32)).to(tl.float16)
        w_hi = w.to(tl.float16)
        w_lo = (w - w_hi.to(tl.float32)).to(tl.float16)
        acc = tl.dot(a_hi, w_hi, acc)
        acc = tl.dot(a_hi, w_lo, acc)
        acc = tl.dot(a_lo, w_hi, acc)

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
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_linear_expm1_kernel[grid](
            x, W, B, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
