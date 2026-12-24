import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_add_kernel(X, OUT, n, BINS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n
    xp = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    lo = xp >= 0.0
    hi = xp <= 1.0
    inr = lo & hi
    binf = tl.where(inr, tl.floor(xp.to(tl.float64) * BINS).to(tl.float32), 0.0)
    bidx = tl.minimum(binf, (BINS - 1).to(tl.float32)).to(tl.int32)
    c = tl.where(inr, 1.0, 0.0).to(tl.float32)
    tl.atomic_add(OUT + bidx, c, mask=inr)


@triton.jit
def _copy_store_kernel(SRC, DST, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    val = tl.load(SRC + offs, mask=mask, other=0.0)
    tl.store(DST + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        xp = x + self.add_scalar
        n = xp.numel()
        out = torch.zeros((10,), device=xp.device, dtype=torch.float32)
        BLOCK = 1024
        _histc_add_kernel[(triton.cdiv(n, BLOCK),)](xp, out, n, BINS=10, BLOCK=BLOCK)
        ret = torch.empty((10,), device=xp.device, dtype=torch.float32)
        _copy_store_kernel[(1,)](out, ret, 10, BLOCK=16)
        return ret


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
