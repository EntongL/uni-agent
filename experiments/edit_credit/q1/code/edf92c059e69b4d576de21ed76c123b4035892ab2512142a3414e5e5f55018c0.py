import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # round half to even (banker's rounding), matching torch.round
    floor_x = tl.floor(x)
    frac = x - floor_x
    is_half = (frac == 0.5)
    # when exactly .5, round to the even integer
    even_adj = tl.where((floor_x % 2) == 0, floor_x, floor_x + 1.0)
    xr = tl.where(is_half, even_adj, tl.floor(x + 0.5))

    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(xr))
    tl.store(out_ptr + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
