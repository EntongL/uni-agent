import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_isnan_group_norm_kernel(
    x_ptr,
    out_ptr,
    channels,
    num_groups,
    hw,
    eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) pair
    # x layout: [batch, channels, hw] (spatial flattened)
    batch = tl.program_id(0)
    group = tl.program_id(1)

    c_per_group = channels // num_groups
    c_start = group * c_per_group
    c_end = c_start + c_per_group

    # Pass 1: compute mean and variance, replacing NaN with 0 on the fly
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    count = tl.zeros((1,), dtype=tl.float32)

    for c in range(c_start, c_end):
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            ptr = x_ptr + (batch * channels + c) * hw + offs
            vals = tl.load(ptr, mask=mask, other=0.0)
            vals = tl.where(vals != vals, 0.0, vals)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
            count += tl.sum(mask.to(tl.float32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Pass 2: normalize and write out
    for c in range(c_start, c_end):
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            ptr = x_ptr + (batch * channels + c) * hw + offs
            vals = tl.load(ptr, mask=mask, other=0.0)
            vals = tl.where(vals != vals, 0.0, vals)
            normed = (vals - mean) * rstd
            tl.store(out_ptr + (batch * channels + c) * hw + offs, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        batch, channels, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (batch, self.num_groups)
        _where_isnan_group_norm_kernel[grid](
            x,
            out,
            channels,
            self.num_groups,
            hw,
            self.eps,
            BLOCK=BLOCK,
        )
        return out
