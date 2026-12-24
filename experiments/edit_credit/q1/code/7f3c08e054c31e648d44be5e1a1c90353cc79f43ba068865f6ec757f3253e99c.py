import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for i in tl.range(0, X.numel(), BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        acc += tl.load(X + offs)
    s = tl.sum(acc, 0)
    tl.store(OUT, s)


@triton.jit
def _sq_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for i in tl.range(0, X.numel(), BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        v = tl.load(X + offs)
        acc += v * v
    s = tl.sum(acc, 0)
    tl.store(OUT, s)


@triton.jit
def _hs_kernel(X, Y, MU, SQ, n, BLOCK_SIZE: tl.constexpr):
    mu = tl.load(MU)
    sq = tl.load(SQ)
    nn = tl.cast(n, X.dtype.element_ty)
    var = sq / nn - mu * mu
    std = tl.sqrt(var)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    z = (x - mu) / std
    ys = z * (1.0 / 6.0) + 0.5
    ys = tl.maximum(0.0, tl.minimum(1.0, ys))
    tl.store(Y + offs, ys, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        xflat = x.reshape(-1)
        MB = 4096
        mu = torch.empty(1, device=x.device, dtype=x.dtype)
        sq = torch.empty(1, device=x.device, dtype=x.dtype)
        _mean_kernel[(1,)](xflat, mu, BLOCK_SIZE=MB)
        _sq_kernel[(1,)](xflat, sq, BLOCK_SIZE=MB)
        grid = (triton.cdiv(n, MB),)
        _hs_kernel[grid](xflat, out, mu, sq, n, BLOCK_SIZE=MB)
        return out
