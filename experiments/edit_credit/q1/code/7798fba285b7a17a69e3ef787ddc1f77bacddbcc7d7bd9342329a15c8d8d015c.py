import torch
import torch.nn as nn
import triton
import triton.language as tl


_EPS = 1e-8


@triton.jit
def _cos_dim1_kernel(X, IDX, OUT, N, K, M, eps,
                     BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    idx = tl.load(IDX + offs_m, mask=mask_m, other=0)
    xp = X + row * K + idx
    xv = tl.load(xp, mask=mask_m, other=0.0)
    ss = tl.sum(xv * xv)
    n = tl.sqrt(ss)
    n = tl.maximum(n, eps)
    out = ss / (n * n)
    tl.store(OUT + row, out)


@triton.jit
def _cos_dim0_kernel(X, IDX, OUT, N, K, M, eps,
                     BLOCK_K: tl.constexpr):
    m = tl.program_id(0)
    j = tl.load(IDX + m)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    xv = tl.load(X + j * K + offs_k, mask=mask_k, other=0.0)
    ss = tl.sum(xv * xv)
    n = tl.sqrt(ss)
    n = tl.maximum(n, eps)
    out = ss / (n * n)
    tl.store(OUT + m, out)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.dim = dim
        self.index = index

    def forward(self, x):
        x = x.contiguous()
        idx = self.index.contiguous()
        M = idx.shape[0]
        x2 = x.reshape(-1) if x.dim() != 2 else x
        # handle only 2D reference shape (N, K)
        if x.dim() == 2:
            N, K = x.shape
        else:
            # flatten leading into N for dim=1 style not expected; fallback general
            N, K = x.shape[0], x.numel() // x.shape[0]
        ftype = x.dtype
        xf = x.to(torch.float32)
        if self.dim == 1:
            out = torch.empty((N,), device=x.device, dtype=torch.float32)
            BLOCK_M = _next_pow2(max(M, 1))
            _cos_dim1_kernel[(N,)](xf, idx, out, N, K, M, _EPS,
                                   BLOCK_M=BLOCK_M)
        else:
            out = torch.empty((M,), device=x.device, dtype=torch.float32)
            BLOCK_K = _next_pow2(max(K, 1))
            _cos_dim0_kernel[(M,)](xf, idx, out, N, K, M, _EPS,
                                   BLOCK_K=BLOCK_K)
        return out.to(ftype)
