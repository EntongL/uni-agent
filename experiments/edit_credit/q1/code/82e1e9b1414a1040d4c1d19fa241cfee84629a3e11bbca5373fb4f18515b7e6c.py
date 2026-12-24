import math
import torch
import triton
import triton.language as tl


@triton.jit
def _rint_f32(x):
    # round half to even, portable
    fl = tl.floor(x)
    frac = x - fl
    # half to even: round up when frac>0.5 or (frac==0.5 and floor is odd)
    up = tl.where(frac > 0.5, 1.0,
                  tl.where(frac == 0.5, tl.where((fl.to(tl.int32) & 1) == 1, 1.0, 0.0), 0.0))
    r = fl + up
    # handle negatives: floor works for negatives too in this formulation? verify via symmetry
    return r


@triton.jit
def _sinc_round_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xr = _rint_f32(x)
    pixr = 3.14159265358979323846 * xr
    s = tl.sin(pixr)
    denom = tl.where(xr == 0.0, 1.0, pixr)
    val = s / denom
    val = tl.where(xr == 0.0, 1.0, val)
    tl.store(OUT + offsets, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sinc_round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
