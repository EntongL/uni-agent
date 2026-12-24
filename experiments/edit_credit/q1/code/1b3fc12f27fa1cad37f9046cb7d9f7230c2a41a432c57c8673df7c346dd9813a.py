import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_add_kernel(
    X, S, OUT,
    n,
    BINS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    s = tl.load(S)
    v = (x + s).to(tl.float32)
    lo = v >= 0.0
    hi = v <= 1.0
    inr = lo & hi
    binf = tl.where(inr, tl.floor(v.to(tl.float64) * BINS).to(tl.float32), 0.0)
    bidx = tl.minimum(binf, (BINS - 1).to(tl.float32)).to(tl.int32)
    c = tl.where(inr, 1.0, 0.0).to(tl.float32)
    tl.atomic_add(OUT + bidx, c, mask=inr)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        n = x.numel()
        out = torch.zeros((10,), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _histc_add_kernel[grid](
            x,
            self.add_scalar,
            out,
            n,
            BINS=10,
            BLOCK=BLOCK,
        )
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
