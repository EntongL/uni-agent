import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_round_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    # round half to even (matches torch.round)
    r = tl.math.floor(y + 0.5)
    # fix up the half-to-even case: when y is exactly x.5, round to even
    frac = y - tl.math.floor(y)
    is_half = (frac == 0.5)
    floor_val = tl.math.floor(y)
    # if the integer part is odd and exactly half, subtract 1
    adjust = tl.where(is_half & (floor_val.to(tl.int32) % 2 != 0), -1.0, 0.0)
    result = tl.where(is_half, floor_val + adjust, r)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _tanh_round_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
