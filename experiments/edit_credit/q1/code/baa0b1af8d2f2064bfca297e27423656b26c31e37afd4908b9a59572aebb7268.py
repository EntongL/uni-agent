import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_any_kernel(X, OUT, dptr, tptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # IEEE fmod(x, d) == x - floor(x/d)*d ; one input tile per program.
    dv = tl.load(dptr)          # fp32 scalar divisor
    tv = tl.load(tptr)          # fp32 scalar tolerance
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(X + offs, mask=mask, other=0.0)
    q = tl.floor(xv / dv)
    rem = xv - q * dv           # elementwise fmod residual
    hit_bool = rem > tv         # per-element predicate
    hit_i = hit_bool.to(tl.int32)
    masked_i = tl.where(mask, hit_i, 0)
    tile_hit = tl.max(masked_i, 0)   # inclusive-OR across the tile
    if tile_hit > 0:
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
