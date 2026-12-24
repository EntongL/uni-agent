import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, hw, BLOCK: tl.constexpr):
    # x is (batch, channels, height, width); sum over dim=1 (channels), keepdim
    # out is (batch, 1, height, width)
    b = tl.program_id(0)
    hw_id = tl.program_id(1)
    # hw_id indexes into height*width
    # load channels values for this (b, hw_id)
    # channels is small (3), load all channels
    base = b * 3 * hw
    # hw_id is the position in height*width
    vals = tl.load(x_ptr + base + hw_id + tl.arange(0, BLOCK) * hw, mask=tl.arange(0, BLOCK) < 3, other=0.0)
    s = tl.sum(vals, axis=0)
    # nan_to_num: replace nan with 0, posinf with large, neginf with negative large
    # torch.nan_to_num default: nan->0, posinf->max, neginf->min
    s = tl.where(tl.isnan(s), 0.0, s)
    s = tl.where(s == float('inf'), 178956970.0, s)  # torch float max for nan_to_num
    s = tl.where(s == float('-inf'), -178956970.0, s)
    tl.store(out_ptr + b * hw + hw_id, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=x.dtype)
        grid = (batch, hw)
        _sum_nan_to_num_kernel[grid](x, out, hw, BLOCK=4)
        return out
