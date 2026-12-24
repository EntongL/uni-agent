import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


@triton.jit
def _fmod_any_kernel(X, OUT, dptr, tptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # One input tile per program; grid = cdiv(n, BLOCK) covers the whole tensor.
    dscalar = tl.load(dptr)          # fp32 divisor constant
    tscalar = tl.load(tptr)          # fp32 tolerance constant
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(X + offs, mask=mask, other=0.0)
    dv = tl.full((BLOCK_SIZE,), dscalar, tl.float32)
    tv = tl.full((BLOCK_SIZE,), tscalar, tl.float32)
    xf = tld.fmod(xv, dv)            # IEEE fmod == torch.fmod bitwise for fp32
    per = tl.where(mask, (xf > tv).to(tl.int32), 0)
    tile_hit = tl.max(per, 0)        # inclusive OR across this tile
    if tile_hit != 0:
        tl.atomic_or(OUT, tl.full((), 1, tl.int32))


class ModelNew(nn.Module):
    def __init__(self, divisor, tolerance):
        super().__init__()
        self.divisor = divisor
        self.tolerance = tolerance

    def forward(self, x):
        dev = x.device
        hit = torch.zeros(1, dtype=torch.int32, device=dev)
        dv_h = torch.empty(1, dtype=torch.float32, device=dev)
        dv_h.fill_(float(self.divisor))
        tv_h = torch.empty(1, dtype=torch.float32, device=dev)
        tv_h.fill_(float(self.tolerance))
        xf32 = x.to(torch.float32).reshape(-1)
        n = int(xf32.numel())
        if n == 0:
            return torch.zeros((), dtype=torch.bool, device=dev)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_any_kernel[grid](xf32, hit, dv_h, tv_h, n, BLOCK_SIZE=BLOCK_SIZE)
        return (hit.reshape(1)[0] != 0).to(torch.bool).reshape(())
