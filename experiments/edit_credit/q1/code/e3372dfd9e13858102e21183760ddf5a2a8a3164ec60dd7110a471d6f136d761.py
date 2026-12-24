import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(X, OUT, n, MB: tl.constexpr):
    acc = tl.zeros((MB,), dtype=X.dtype.element_ty)
    for i in tl.static_range(0, n, MB):
        offs = i + tl.arange(0, MB)
        acc += tl.load(X + offs)
    tl.store(OUT, tl.sum(acc, 0))


@triton.jit
def _sq_kernel(X, OUT, n, MB: tl.constexpr):
    acc = tl.zeros((MB,), dtype=X.dtype.element_ty)
    for i in tl.static_range(0, n, MB):
        offs = i + tl.arange(0, MB)
        v = tl.load(X + offs)
        acc += v * v
    tl.store(OUT, tl.sum(acc, 0))


@triton.jit
def _hs_kernel(X, Y, MU, SQ, n, MB: tl.constexpr):
    mu = tl.load(MU)
    sq = tl.load(SQ)
    nf = tl.cast(n, X.dtype.element_ty)
    std = tl.sqrt(sq / nf - mu * mu)
    pid = tl.program_id(0)
    offs = pid * MB + tl.arange(0, MB)
    x = tl.load(X + offs)
    x2 = 2.0 * x
    ax = tl.maximum(x2, 0.0)
    sp = ax + tl.log(1.0 + tl.exp(-tl.abs(x2)))
    mish2 = x2 * sp
    # candidate2 = (x-mu)/std ; candidate3 = mish(2x)
    out = (x - mu) / std
    out = tl.where(mish2 > 0.5, mish2, out)
    tl.store(Y + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        xflat = x.reshape(-1)
        MB = 1024
        mu = torch.empty(1, device=x.device, dtype=x.dtype)
        sq = torch.empty(1, device=x.device, dtype=x.dtype)
        _mean_kernel[(1,)](xflat, mu, n, MB=MB)
        _sq_kernel[(1,)](xflat, sq, n, MB=MB)
        _hs_kernel[(n // MB,)](xflat, out, mu, sq, n, MB=MB)
        return out
