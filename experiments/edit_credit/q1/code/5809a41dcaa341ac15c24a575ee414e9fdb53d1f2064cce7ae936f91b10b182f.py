import torch
import torch.nn as nn
import triton
import triton.language as tl


_EPS = 1e-8


@triton.jit
def _cos_select_kernel(X, IDX, OUT, N, K, M, eps,
                       DIM: tl.constexpr, BLOCK_IN: tl.constexpr):
    if DIM == 1:
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_IN)
        mask = offs < M
        idx = tl.load(IDX + offs, mask=mask, other=0)
        xv = tl.load(X + row * K + idx, mask=mask, other=0.0)
        ss = tl.sum(xv * xv)
        n = tl.sqrt(ss)
        n = tl.maximum(n, eps)
        val = ss / (n * n)
        tl.store(OUT + row, val)
    else:
        m = tl.program_id(0)
        j = tl.load(IDX + m)
        offs = tl.arange(0, BLOCK_IN)
        mask = offs < K
        xv = tl.load(X + j * K + offs, mask=mask, other=0.0)
        ss = tl.sum(xv * xv)
        n = tl.sqrt(ss)
        n = tl.maximum(n, eps)
        val = ss / (n * n)
        tl.store(OUT + m, val)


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
        N, K = x.shape
        dim = int(self.dim)
        if dim == 1:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            R = N
            RED = M
        else:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            R = M
            RED = K
        BLOCK_IN = _next_pow2(RED)
        _cos_select_kernel[(R,)](x, idx, out, N, K, M, _EPS,
                                 DIM=dim, BLOCK_IN=BLOCK_IN)
        return out
