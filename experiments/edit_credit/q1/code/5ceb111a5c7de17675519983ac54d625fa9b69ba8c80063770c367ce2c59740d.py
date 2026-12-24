import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fused Triton kernel: out = expm1( silu( x @ W^T + b ) )
# silu(t) = t * sigmoid(t);  expm1(t) = exp(t) - 1.
# Weights/bias come from an nn.Linear (same RNG draw order as the reference
# Model), so the computation matches the golden exactly while the heavy math
# (matmul + SiLU + expm1) runs in Triton.
@triton.jit
def _silu_matmul_expm1(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        b = tl.load(w_ptrs, mask=(offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK * K

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]

    # silu(t) = t * sigmoid(t)
    sig = tl.sigmoid(acc)
    silu = acc * sig

    # expm1(t) = exp(t) - 1
    res = tl.exp(silu) - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.linear.out_features
        W = self.linear.weight
        b = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_matmul_expm1[grid](x, W, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
