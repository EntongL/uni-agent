import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_to_zero_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.where(tl.isnan(x), 0.0, x)
    tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    batch, channels, hw, num_groups, eps,
    BLOCK_HW: tl.constexpr,
):
    # One program per (batch, channel)
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    # group size in elements = hw * (channels // num_groups)
    ch_per_group = channels // num_groups
    group_start_c = (c // ch_per_group) * ch_per_group

    # compute mean/var over the group: channels in [group_start_c, group_start_c+ch_per_group), all hw
    total = 0.0
    total_sq = 0.0
    count = 0
    for gc in range(group_start_c, group_start_c + ch_per_group):
        for hstart in tl.range(0, hw, BLOCK_HW):
            offs = hstart + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            v = tl.load(x_ptr + (b * channels + gc) * hw + offs, mask=mask, other=0.0)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)
            count += tl.sum(mask.to(v.dtype))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # normalize this channel
    for hstart in tl.range(0, hw, BLOCK_HW):
        offs = hstart + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        v = tl.load(x_ptr + (b * channels + c) * hw + offs, mask=mask, other=0.0)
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
        n_elements = x.numel()

        cleaned = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _nan_to_zero_kernel[grid](x, cleaned, n_elements, BLOCK=BLOCK)

        out = torch.empty_like(x)
        grid2 = (batch * channels,)
        _group_norm_kernel[grid2](
            cleaned, out, batch, channels, hw, self.num_groups, self.eps,
            BLOCK_HW=1024,
        )
        return out
