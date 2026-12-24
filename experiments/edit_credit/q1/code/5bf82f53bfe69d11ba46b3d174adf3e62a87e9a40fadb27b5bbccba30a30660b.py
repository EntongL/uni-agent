import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(X, W, Bias, Out,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # X: (M, K) row-major, W: (N, K) row-major, Bias: (N,), Out: (M, N) row-major
    # out[m, n] = sum_k X[m, k] * W[n, k] + Bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        mask_k = offs_k < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    b_bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc = acc + b_bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _act_kernel(X, Out, total, BLOCK_SIZE: tl.constexpr):
    # Fused ELU + hardshrink elementwise over a flattened tensor.
    # ELU: x if x>0 else expm1(x); hardshrink: x if |x|>0.5 else 0
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x > 0.0, x, tl.exp(x) - 1.0)
    y = tl.where(tl.abs(y) > 0.5, y, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1 / (in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        w = self.weight.contiguous()
        b = self.bias.contiguous()
        lin = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](x, w, b, lin, M, N, K, BM=BM, BN=BN, BK=BK)

        out = torch.empty_like(lin)
        total = M * N
        BLOCK_SIZE = 256
        _act_kernel[(triton.cdiv(total, BLOCK_SIZE),)](lin, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
