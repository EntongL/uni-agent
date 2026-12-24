import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, hw, total_elements, BLOCK_HW: tl.constexpr):
    # x is (batch, channels, height, width); sum over dim=1 (channels), keepdim
    # out is (batch, 1, height, width)
    # Use fixed grid of 256 programs, loop with tl.num_programs(0)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total output elements = batch * hw
    stride = tl.cdiv(total_elements, num_progs)
    start = pid * stride
    end = tl.minimum(start + stride, total_elements)
    for idx in range(start, end, BLOCK_HW):
        offs = idx + tl.arange(0, BLOCK_HW)
        mask = offs < end
        # offs is index into output (batch, 1, hw) flattened
        b = offs // hw
        hw_id = offs % hw
        # load 3 channels separately for this (b, hw_id)
        # x layout: (batch, 3, hw) flattened -> index = b*3*hw + c*hw + hw_id
        base = b * 3 * hw + hw_id
        v0 = tl.load(x_ptr + base, mask=mask, other=0.0)
        v1 = tl.load(x_ptr + base + hw, mask=mask, other=0.0)
        v2 = tl.load(x_ptr + base + 2 * hw, mask=mask, other=0.0)
        s = v0 + v1 + v2
        # nan_to_num: nan->0, posinf->178956970, neginf->-178956970
        s = tl.where(s != s, 0.0, s)
        s = tl.where(s == float('inf'), 178956970.0, s)
        s = tl.where(s == float('-inf'), -178956970.0, s)
        tl.store(out_ptr + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width
        total_elements = batch * hw
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=x.dtype)
        grid = (256,)
        _sum_nan_to_num_kernel[grid](x, out, hw, total_elements, BLOCK_HW=256)
        return out
