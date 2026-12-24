import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)

    # torch.round == round-half-to-even (banker's rounding)
    fl = tl.floor(x)
    frac = x - fl
    # round up when frac > 0.5, or exact half with an odd floor (tie -> even)
    fl_int = fl.to(tl.int32)
    tie_to_upper = (frac == 0.5) & ((fl_int & 1) == 1)
    round_up = (frac > 0.5) | tie_to_upper
    xr = fl + round_up.to(x.dtype)

    # softplus with beta=1, threshold=20: log(1+exp(x)) for x < 20 else x
    sp = tl.log(1.0 + tl.exp(xr))
    sp = tl.where(xr > 20.0, xr, sp)

    tl.store(Y + block_offset, sp, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_softplus_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
