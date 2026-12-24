import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(X, W, Bias, Out,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Triton fused Linear: Out[m, n] = sum_k X[m, k] * W[n, k] + Bias[n]
    # X: (M, K) row-major, W: (N, K) row-major, Bias: (N,), Out: (M, N) row-major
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
def _hardshrink_kernel(X, Out, total, BLOCK_SIZE: tl.constexpr):
    # F.hardshrink elementwise: y = x if |x| > 0.5 else 0.0
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.where(tl.abs(x) > 0.5, x, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        x = x.contiguous()
        w = w.contiguous()
        b = b.contiguous()

        # Linear projection computed by a Triton fused GEMM kernel.
        lin = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = BN = BK = 64
        _gemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b, lin, M, N, K, BM=BM, BN=BN, BK=BK)

        # Activation stage mirroring the reference F.elu -> F.hardshrink order.
        e = F.elu(lin)
        total = e.numel()
        BLOCK_SIZE = 256
        out = torch.empty_like(e)
        _hardshrink_kernel[(triton.cdiv(total, BLOCK_SIZE),)](e, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
