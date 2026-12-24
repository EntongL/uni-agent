import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


@triton.jit
def _fused_acos_log2_kernel(inp, res, total, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = idx < total
    v = tl.load(inp + idx, mask=valid, other=0.0)
    # Initial acos estimate from libdevice, then refine with Newton's method
    # on f(y) = cos(y) - v, f'(y) = -sin(y): y <- y - f/f' = y + (cos(y)-v)/sin(y)
    y = libdevice.acos(v)
    for _ in tl.static_range(2):
        s = tl.sin(y)
        c = tl.cos(y)
        y = y + (c - v) / s
    out = tl.log2(y)
    tl.store(res + idx, out, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = torch.empty_like(x)
        numel = x.numel()
        TILE = 128
        grid = (triton.cdiv(numel, TILE),)
        _fused_acos_log2_kernel[grid](x, result, numel, TILE=TILE)
        return [result]
