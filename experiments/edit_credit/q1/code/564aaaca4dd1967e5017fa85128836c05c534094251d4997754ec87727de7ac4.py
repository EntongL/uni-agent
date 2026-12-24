import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sanitize_nan_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(tl.isnan(x), 0.0, x)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    pid = tl.program_id(0)
    b = pid // num_groups
    g = pid % num_groups

    c_per_group = channels // num_groups
    c_start = g * c_per_group
    c_end = c_start + c_per_group

    # Compute mean and variance over the group's channels and spatial dims.
    # Total elements in group = c_per_group * height * width
    group_size = c_per_group * height * width
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)

    # Iterate over the group elements in tiles
    base = b * channels * height * width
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
                total += tl.sum(x)
                total_sq += tl.sum(x * x)

    mean = tl.sum(total) / group_size
    var = tl.sum(total_sq) / group_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize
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
        sanitized = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SAN = 1024
        grid_san = (triton.cdiv(n_elements, BLOCK_SAN),)
        _sanitize_nan_kernel[grid_san](x, sanitized, n_elements, BLOCK=BLOCK_SAN)

        batch = x.shape[0]
        channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty_like(x)
        grid_gn = (batch * self.num_groups,)
        _group_norm_kernel[grid_gn](
            sanitized, out,
            batch, channels, height, width,
            self.num_groups, self.eps,
            BLOCK=32,
        )
        return out
