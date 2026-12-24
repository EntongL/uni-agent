import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.round is round-half-to-even (banker's rounding)
    fl = tl.floor(x)
    frac = x - fl
    up = tl.where(frac > 0.5, fl + 1.0, fl)
    down = tl.where(frac < 0.5, fl, fl + 1.0)
    # when frac == 0.5, pick the even integer
    even_up = (fl + 1.0) * 0.5 == tl.floor((fl + 1.0) * 0.5)
    rounded = tl.where(frac == 0.5, tl.where(even_up, fl + 1.0, fl),
                       tl.where(frac > 0.5, fl + 1.0, fl))
    # softplus: log(1 + exp(x)), numerically stable
    result = tl.log(1.0 + tl.exp(rounded))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
