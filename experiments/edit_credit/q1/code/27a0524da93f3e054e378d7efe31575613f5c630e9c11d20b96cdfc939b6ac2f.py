import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu(z):
    # F.elu(x) = x if x > 0 else expm1(x)
    return tl.where(z > 0.0, z, tl.exp(z) - 1.0)


@triton.jit
def _hardshrink(x):
    # F.hardshrink(x, lambda=0.5) = x if x > 0.5 or x < -0.5 else 0
    return tl.where((x > 0.5) | (x < -0.5), x, 0.0)


@triton.jit
def _fused_linear_elu_hardshrink(
    x_ptr,      # (M, K) fp32, row-major
    w_ptr,      # (N, K) fp32, row-major  (nn.Linear weight)
    b_ptr,      # (N,)   fp32
    out_ptr,    # (M, N) fp32, row-major
    M, K, N,
    BN: tl.constexpr,
    BK: tl.constexpr,
    M_FULL: tl.constexpr,
):
    pid_n = tl.program_id(0)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # acc[m, n] = sum_k x[m, k] * w[n, k]   -> (M, BN)
    acc = tl.zeros((M, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptr + tl.arange(0, M)[:, None] * K + offs_k[None, :])   # (M, BK)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None])            # (BK, BN)
        acc += tl.dot(a, b)
        offs_k += BK

    bias = tl.load(b_ptr + offs_n)
    z = acc + bias[None, :]
    z = _elu(z)
    z = _hardshrink(z)

    tl.store(out_ptr + tl.arange(0, M)[:, None] * N + offs_n[None, :], z)


@triton.jit
def _fused_linear_elu_hardshrink_padded(
    x_ptr,      # (M, K) fp32, row-major
    w_ptr,      # (N, K) fp32, row-major
    b_ptr,      # (N,)   fp32
    out_ptr,    # (M, N) fp32, row-major
    M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :])            # (BM, BK)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None])            # (BK, BN)
        acc += tl.dot(a, b)
        offs_k += BK

    bias = tl.load(b_ptr + offs_n)
    z = acc + bias[None, :]
    z = _elu(z)
    z = _hardshrink(z)

    o_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    if M == 16:
        tl.store(o_ptrs, z)
    else:
        omask = offs_m < M
        tl.store(o_ptrs, z, mask=omask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        NPROG = 16
        BN = 128
        BK = 64
        grid = (NPROG,)

        if M == 16:
            _fused_linear_elu_hardshrink[grid](
                x, w, b, out,
                M, K, N,
                BN=BN, BK=BK, M_FULL=True,
                num_warps=4,
            )
        else:
            BM = 16
            grid = ((N + BN - 1) // BN, (M + BM - 1) // BM)
            _fused_linear_elu_hardshrink_padded[grid](
                x, w, b, out,
                M, K, N,
                BM=BM, BN=BN, BK=BK,
                num_warps=4,
            )
        return out
