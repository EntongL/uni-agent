import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sanitize_kernel(x_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.where(tl.isnan(x), 0.0, x)
    tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _group_norm_kernel(x_ptr, out_ptr, channels, height_width, num_groups,
                       eps, group_size, block_size: tl.constexpr):
    # grid: (batch, channels)
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    base = batch * channels * height_width + channel * height_width
    # compute mean and variance over the group (all channels in this group)
    group_idx = channel // (channels // num_groups)
    c_per_group = channels // num_groups
    total = 0.0
    total_sq = 0.0
    for c in range(group_idx * c_per_group, (group_idx + 1) * c_per_group):
        cbase = batch * channels * height_width + c * height_width
        for start in range(0, height_width, block_size):
            offs = start + tl.arange(0, block_size)
            mask = offs < height_width
            v = tl.load(x_ptr + cbase + offs, mask=mask)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)
    n = c_per_group * height_width
    mean = total / n
    var = total_sq / n - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # normalize this channel
    for start in range(0, height_width, block_size):
        offs = start + tl.arange(0, block_size)
        mask = offs < height_width
        v = tl.load(x_ptr + base + offs, mask=mask)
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
        sanitized = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid1 = (triton.cdiv(n_elements, block_size),)
        _sanitize_kernel[grid1](x, sanitized, n_elements, block_size=block_size)
        batch = x.shape[0]
        height_width = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        grid2 = (batch, self.channels)
        _group_norm_kernel[grid2](
            sanitized, out, self.channels, height_width, self.num_groups,
            self.eps, 0, block_size=1024)
        return out
