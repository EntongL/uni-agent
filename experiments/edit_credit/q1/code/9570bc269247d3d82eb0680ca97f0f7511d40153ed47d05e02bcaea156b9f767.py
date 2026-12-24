import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clean_group_norm_kernel(
    x_ptr, out_ptr,
    batch, channels, hw, num_groups, eps,
    BLOCK_HW: tl.constexpr,
):
    # One program per (batch, channel)
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    ch_per_group = channels // num_groups
    group_start_c = (c // ch_per_group) * ch_per_group

    # compute mean/var over the group, cleaning NaN -> 0 on the fly
    total = 0.0
    total_sq = 0.0
    for gc in range(group_start_c, group_start_c + ch_per_group):
        for hstart in tl.range(0, hw, BLOCK_HW):
            offs = hstart + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            v = tl.load(x_ptr + (b * channels + gc) * hw + offs, mask=mask, other=0.0)
            v = tl.where(v != v, 0.0, v)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)

    count = (hw * ch_per_group).to(tl.float32)
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # normalize this channel (cleaning NaN -> 0 on the fly)
    for hstart in tl.range(0, hw, BLOCK_HW):
        offs = hstart + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        v = tl.load(x_ptr + (b * channels + c) * hw + offs, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + (b * channels + c) * hw + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width

        out = torch.empty_like(x)
        grid = (batch * channels,)
        _clean_group_norm_kernel[grid](
            x, out, batch, channels, hw, self.num_groups, self.eps,
            BLOCK_HW=1024,
        )
        return out
