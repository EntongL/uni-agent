import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _silu_expm1_kernel(X, OUT, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    sig = tl.sigmoid(x)
    y = x * sig
    e = tl.exp(y) - 1.0
    tl.store(OUT + offs, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)
        self._lin = torch.empty((0,), device='cpu')

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        w = self.linear.weight
        b = self.linear.bias

        z = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64 if M >= 64 else 16
        BN = 64 if N >= 64 else 16
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](x, w, b, z, M, N, K, BM=BM, BN=BN, BK=BK)

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK = 1024
        _silu_expm1_kernel[(triton.cdiv(total, BLOCK),)](z, y, total, BLOCK=BLOCK)
        return y
