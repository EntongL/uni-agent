import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    # round-to-nearest-even (matches torch.round / banker's rounding)
    sgn = tl.where(x < 0, -1.0, 1.0)
    xa = tl.abs(x)
    fl = tl.floor(xa)
    frac = xa - fl
    d = tl.where(frac < 0.5, fl, fl + 1.0)
    tie = frac == 0.5
    fl_int = tl.cast(fl, tl.int32)
    fl_even = tl.where((fl_int & 1) == 0, fl, fl + 1.0)
    d = tl.where(tie, fl_even, d)
    y = d * sgn
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        x = torch.clone(x)
        y = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _round_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
