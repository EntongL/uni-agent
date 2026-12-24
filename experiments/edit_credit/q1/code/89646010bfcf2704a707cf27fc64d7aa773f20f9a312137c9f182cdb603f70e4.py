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
    channels, num_groups, height, width, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    # Group size in channels = channels // num_groups
    b = tl.program_id(0)
    g = tl.program_id(1)
    channels_per_group = channels // num_groups
    spatial = height * width

    # Compute mean and variance over the group's channels for this batch.
    # Total elements in group = channels_per_group * spatial
    group_size = channels_per_group * spatial
    total = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    total_sq = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_size
        # channel = offs // spatial, pixel = offs % spatial
        # linear index in [channels, height, width]
        lin = (b * channels + g * channels_per_group + (offs // spatial)) * spatial + (offs % spatial)
        v = tl.load(x_ptr + lin, mask=mask, other=0.0)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    mean = tl.sum(total) / group_size
    var = tl.sum(total_sq) / group_size - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize and store
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_size
        lin = (b * channels + g * channels_per_group + (offs // spatial)) * spatial + (offs % spatial)
        v = tl.load(x_ptr + lin, mask=mask, other=0.0)
        y = (v - mean) * rstd
        tl.store(out_ptr + lin, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        n_elements = x.numel()

        cleaned = torch.empty_like(x)
        BLOCK_CLEAN = 1024
        grid_clean = (triton.cdiv(n_elements, BLOCK_CLEAN),)
        _nan_to_zero_kernel[grid_clean](x, cleaned, n_elements, BLOCK=BLOCK_CLEAN)

        out = torch.empty_like(x)
        BLOCK_NORM = 1024
        grid_norm = (batch, self.num_groups)
        _group_norm_kernel[grid_norm](
            cleaned, out,
            channels, self.num_groups, height, width, self.eps,
            BLOCK=BLOCK_NORM,
        )
        return out
