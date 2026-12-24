import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr,
    out_ptr,
    channels,
    num_groups,
    hw,
    eps,
    BLOCK: tl.constexpr,
):
    # x layout: [batch, channels, hw] flattened spatially
    # Each program handles one (batch, group) pair
    batch = tl.program_id(0)
    group = tl.program_id(1)

    c_start = group * (channels // num_groups)
    c_end = c_start + (channels // num_groups)

    # Compute mean and variance over the group's channels and spatial dims
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    count = tl.zeros((1,), dtype=tl.float32)

    for c in range(c_start, c_end):
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            ptr = x_ptr + (batch * channels + c) * hw + offs
            vals = tl.load(ptr, mask=mask, other=0.0)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
            count += tl.sum(mask.to(tl.float32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize and write out
    for c in range(c_start, c_end):
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            ptr = x_ptr + (batch * channels + c) * hw + offs
            vals = tl.load(ptr, mask=mask, other=0.0)
            normed = (vals - mean) * rstd
            out_ptr + (batch * channels + c) * hw + offs
            tl.store(out_ptr + (batch * channels + c) * hw + offs, normed, mask=mask)


@triton.jit
def _where_isnan_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = tl.where(tl.isnan(vals), 0.0, vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        # x shape: [batch, channels, height, width]
        batch, channels, height, width = x.shape
        hw = height * width
        n_elements = x.numel()

        # Step 1: replace NaN with 0
        x_clean = torch.empty_like(x)
        BLOCK_W = 1024
        grid_w = (n_elements + BLOCK_W - 1) // BLOCK_W
        _where_isnan_kernel[(grid_w,)](x, x_clean, n_elements, BLOCK=BLOCK_W)

        # Step 2: group norm
        out = torch.empty_like(x)
        BLOCK_N = 1024
        grid_n = (batch, self.num_groups)
        _group_norm_kernel[grid_n](
            x_clean,
            out,
            channels,
            self.num_groups,
            hw,
            self.eps,
            BLOCK=BLOCK_N,
        )
        return out
