import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_rne_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    fl = x.to(tl.float32)
    flr = tl.math.floor(fl)
    r = fl - flr
    up = flr + 1.0
    is_even = (flr.to(tl.int32) & 1) == 0
    y = tl.where(r > 0.5, up,
                 tl.where(r < 0.5, flr,
                          tl.where(is_even, flr, up)))
    tl.store(y_ptr + offs, y.to(x.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements > 0:
            x = x.contiguous().view(-1)
            out = out.view(-1)
            BLOCK_SIZE = 128
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            _round_rne_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
