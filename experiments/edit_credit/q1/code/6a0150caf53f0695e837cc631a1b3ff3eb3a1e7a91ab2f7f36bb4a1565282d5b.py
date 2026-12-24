import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_group_norm_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    # One program per (batch, group).
    pid = tl.program_id(0)
    b = pid // num_groups
    g = pid % num_groups

    c_per_group = channels // num_groups
    c_start = g * c_per_group
    c_end = c_start + c_per_group

    base = b * channels * height * width
    group_size = c_per_group * height * width

    # Pass 1: sanitize NaN and accumulate sum / sum-of-squares.
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for c in range(c_start, c_end):
        for h in range(0, height, BLOCK):
            offs_h = h + tl.arange(0, BLOCK)
            mask_h = offs_h < height
            for w in range(0, width, BLOCK):
                offs_w = w + tl.arange(0, BLOCK)
                mask_w = offs_w < width
                mask = mask_h[:, None] & mask_w[None, :]
                ptrs = base + (c * height + offs_h[:, None]) * width + offs_w[None, :]
                x = tl.load(x_ptr + ptrs, mask=mask, other=0.0)
                x = tl.where(x != x, 0.0, x)
                total += tl.sum(x)
                total_sq += tl.sum(x * x)

    mean = tl.sum(total) / group_size
    var = tl.sum(total_sq) / group_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: sanitize NaN and normalize.
    for c in range(c_start, c_end):
        for h in range(0, height, BLOCK):
            offs_h = h + tl.arange(0, BLOCK)
            mask_h = offs_h < height
            for w in range(0, width, BLOCK):
                offs_w = w + tl.arange(0, BLOCK)
                mask_w = offs_w < width
                mask = mask_h[:, None] & mask_w[None, :]
                ptrs = base + (c * height + offs_h[:, None]) * width + offs_w[None, :]
                x = tl.load(x_ptr + ptrs, mask=mask, other=0.0)
                x = tl.where(x != x, 0.0, x)
                y = (x - mean) * rstd
                tl.store(out_ptr + ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        batch = x.shape[0]
        channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty_like(x)
        grid = (batch * self.num_groups,)
        _nan_group_norm_kernel[grid](
            x, out,
            batch, channels, height, width,
            self.num_groups, self.eps,
            BLOCK=32,
        )
        return out
