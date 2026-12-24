import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _copy_1d_kernel(src_ptr, dst_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


@triton.jit
def _gemm_silu_expm1_kernel(
    A, B, BIAS, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]  # B[n, k] -> [k, n]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if EVEN_K:
        for _ in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK * K
    else:
        for k0 in range(0, K, BK):
            kmask = (k0 + offs_k) < K
            a = tl.load(a_ptrs, mask=kmask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK * K

    # fuse bias + SiLU + expm1
    bias = tl.load(BIAS + offs_n)
    z = acc + bias[None, :]
    sig = tl.sigmoid(z)
    s = z * sig
    out = tl.exp(s) - 1.0

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out.to(OUT.dtype.element_ty))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

        # Allocate Linear parameters (weight: [out, in], bias: [out]).
        self.linear_weight = nn.Parameter(torch.empty((in_features, in_features), dtype=torch.float32))
        self.linear_bias = nn.Parameter(torch.empty((in_features,), dtype=torch.float32))

        self._init_inputs = torch.randn((in_features, in_features))
        self._init_bias = torch.randn((in_features,))
        # Copy initial values into the parameters with a Triton kernel.
        _copy_1d_kernel[(triton.cdiv(in_features * in_features, 1024),)](
            self._init_inputs, self.linear_weight, in_features * in_features, BLOCK_SIZE=1024)
        _copy_1d_kernel[(triton.cdiv(in_features, 1024),)](
            self._init_bias, self.linear_bias, in_features, BLOCK_SIZE=1024)

    def forward(self, x):
        M = x.shape[0]
        K = x.shape[1]
        N = self.in_features

        A = x.contiguous()
        W = self.linear_weight.contiguous()
        B = self.linear_bias.contiguous()
        out = torch.empty((M, N), dtype=A.dtype, device=A.device)

        BM = 64
        BN = 64
        BK = 64
        EVEN_K = (K % BK == 0)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_silu_expm1_kernel[grid](
            A, W, B, out, M, N, K,
            BM=BM, BN=BN, BK=BK, EVEN_K=EVEN_K,
        )
        return out
