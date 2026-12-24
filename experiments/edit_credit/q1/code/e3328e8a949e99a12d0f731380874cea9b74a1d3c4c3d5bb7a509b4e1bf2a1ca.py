import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(X, OUT, NT: tl.constexpr, MB: tl.constexpr):
    acc = tl.zeros((MB,), dtype=X.dtype.element_ty)
    for i in tl.static_range(0, NT, MB):
        offs = i + tl.arange(0, MB)
        acc += tl.load(X + offs)
    tl.store(OUT, tl.sum(acc, 0))


@triton.jit
def _sq_kernel(X, OUT, NT: tl.constexpr, MB: tl.constexpr):
    acc = tl.zeros((MB,), dtype=X.dtype.element_ty)
    for i in tl.static_range(0, NT, MB):
        offs = i + tl.arange(0, MB)
        v = tl.load(X + offs)
        acc += v * v
    tl.store(OUT, tl.sum(acc, 0))


@triton.jit
def _hs_kernel(X, Y, MU, SQ, NT: tl.constexpr, MB: tl.constexpr):
    mu = tl.load(MU)
    sq = tl.load(SQ)
    nf = tl.cast(NT, X.dtype.element_ty)
    std = tl.sqrt(sq / nf - mu * mu)
    pid = tl.program_id(0)
    offs = pid * MB + tl.arange(0, MB)
    x = tl.load(X + offs)
    x2 = 2.0 * x
    ax = tl.maximum(x2, 0.0)
    sp = ax + tl.log(1.0 + tl.exp(-tl.abs(x2)))
    mish2 = x2 * sp
    cand2 = (x - mu) / std
    out = tl.where(mish2 > 0.5, mish2, cand2)
    tl.store(Y + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        NT = x.numel()
        MB = 1024
        mu = torch.empty(1, device=x.device, dtype=x.dtype)
        sq = torch.empty(1, device=x.device, dtype=x.dtype)
        _mean_kernel[(1,)](x, mu, NT=NT, MB=MB)
        _sq_kernel[(1,)](x, sq, NT=NT, MB=MB)
        _hs_kernel[(NT // MB,)](x, out, mu, sq, NT=NT, MB=MB)
        return out
