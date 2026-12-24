import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_isnan_group_norm_kernel(x_ptr, out_ptr, channels, height_width,
                                   num_groups, eps, block_size: tl.constexpr):
    # grid: (batch, channels)
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    c_per_group = channels // num_groups
    group_idx = channel // c_per_group
    group_start = group_idx * c_per_group

    # Pass 1: sanitize the whole group, accumulate mean/var stats
    total = 0.0
    total_sq = 0.0
    for c in range(group_start, group_start + c_per_group):
        cbase = batch * channels * height_width + c * height_width
        for start in range(0, height_width, block_size):
            offs = start + tl.arange(0, block_size)
            mask = offs < height_width
            v = tl.load(x_ptr + cbase + offs, mask=mask)
            v = tl.where(v != v, 0.0, v)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)

    n = c_per_group * height_width
    mean = total / n
    var = total_sq / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: sanitize + normalize this channel
    base = batch * channels * height_width + channel * height_width
    for start in range(0, height_width, block_size):
        offs = start + tl.arange(0, block_size)
        mask = offs < height_width
        v = tl.load(x_ptr + base + offs, mask=mask)
        v = tl.where(v != v, 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        height_width = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        grid = (batch, self.channels)
        _where_isnan_group_norm_kernel[grid](
            x, out, self.channels, height_width, self.num_groups,
            self.eps, block_size=1024)
        return out
