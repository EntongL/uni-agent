import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_add_kernel(X, S, OUT, n, BINS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    v = x + S
    lo = v >= 0.0
    hi = v <= 1.0
    inr = lo & hi
    binf = tl.where(inr, tl.floor(v.to(tl.float64) * BINS).to(tl.float32), 0.0)
    bidx = tl.minimum(binf, BINS - 1).to(tl.int32)
    c = tl.where(inr, 1.0, 0.0)
    tl.atomic_add(OUT + bidx, c, mask=inr)
    tl.store(OUT + 0, tl.load(OUT + 0), mask=tl.zeros((1,), tl.int1))


@triton.jit
def _store_vec_kernel(OUT, RET, BINS: tl.constexpr):
    idx = tl.arange(0, BINS)
    vals = tl.load(OUT + idx)
    tl.store(RET + idx, vals)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        n = x.numel()
        out = torch.zeros((10,), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        _histc_add_kernel[(triton.cdiv(n, BLOCK),)](x, self.add_scalar, out, n, BINS=10, BLOCK=BLOCK)
        ret = torch.empty((10,), device=x.device, dtype=torch.float32)
        _store_vec_kernel[(1,)](out, ret, BINS=10)
        return ret


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
