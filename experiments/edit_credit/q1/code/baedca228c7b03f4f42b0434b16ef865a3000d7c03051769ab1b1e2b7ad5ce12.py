import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Operator (reference Model.forward):
#     x = self.linear1(x)                 # Linear(128 -> 512)
#     x = torch.maximum(x, torch.zeros_like(x))   # ReLU(x)
#     x = self.softplus(x)                # Softplus(beta=1, threshold=20)
#
# We reproduce the exact reference formula with real Triton kernels:
#   kernel 1:  Linear1 GEMM  -> z = x @ W^T + b      (tl.dot / tl.load / tl.store)
#   kernel 2:  maximum(z, 0) + Softplus  -> y        (tl.load / tl.store)
#
# Kernel 2 mirrors the reference elementwise pipeline one-to-one:
#   m  = maximum(z, 0)
#   sp = softplus(m) = where(m >= 20, m, log(1 + exp(m)))
# (threshold=20 branch taken exactly as nn.Softplus(beta=1, threshold=20).)
# ----------------------------------------------------------------------------


@triton.jit
def _linear1_gemm_kernel(
    x_ptr, w_ptr, b_ptr, z_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # mask the M (row) dimension; N (512) and K (128) are powers of two equal
    # to whole multiples of the tiles, so those tiles are fully in-bounds.
    mask_m = offs_m < M

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # w is nn.Linear weight (N, K); w[n, k] -> w^T[k, n]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _k in tl.range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    z_ptrs = z_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(z_ptrs, acc, mask=mask_m[:, None])


# y = Softplus(maximum(z, 0)); faithful to nn.Softplus(beta=1, threshold=20).
@triton.jit
def _maximum_softplus_kernel(z_ptr, y_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    z = tl.load(z_ptr + offs, mask=mask)
    # maximum(z, 0)
    m = tl.maximum(z, 0.0)
    # softplus(m) = where(m >= threshold, m, log(1 + exp(m)))
    e = tl.exp(m)
    y = tl.where(m >= 20.0, m, tl.log(1.0 + e))
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        self.linear1 = nn.Linear(in_features, self.out_features)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        weight = self.linear1.weight  # (N, K)
        bias = self.linear1.bias      # (N,)

        z = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM, BN, BK = 16, 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear1_gemm_kernel[grid](x, weight, bias, z, M, N, K,
                                   BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        out = torch.empty_like(z)
        total = M * N
        BLK = 1024
        _maximum_softplus_kernel[(triton.cdiv(total, BLK),)](z, out, total, BLOCK=BLK)
        return out
