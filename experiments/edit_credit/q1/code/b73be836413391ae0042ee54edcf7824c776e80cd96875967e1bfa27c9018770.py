import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_nan_group_norm_kernel(
    x_ptr, out_ptr,
    channels, num_groups, height, width, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    b = tl.program_id(0)
    g = tl.program_id(1)
    channels_per_group = channels // num_groups
    spatial = height * width
    group_size = channels_per_group * spatial

    # Pass 1: zero-out NaNs on the fly, accumulate sum for the mean.
    total = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_size
        ch = g * channels_per_group + (offs // spatial)
        lin = (b * channels + ch) * spatial + (offs % spatial)
        v = tl.load(x_ptr + lin, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        total += v
    mean = tl.sum(total) / group_size

    # Pass 2: numerically stable variance = E[(x - mean)^2].
    var_acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_size
        ch = g * channels_per_group + (offs // spatial)
        lin = (b * channels + ch) * spatial + (offs % spatial)
        v = tl.load(x_ptr + lin, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        d = v - mean
        var_acc += d * d
    var = tl.sum(var_acc) / group_size
    rstd = tl.math.rsqrt(var + eps)

    # Pass 3: normalize (with NaN zeroed) and store.
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_size
        ch = g * channels_per_group + (offs // spatial)
        lin = (b * channels + ch) * spatial + (offs % spatial)
        v = tl.load(x_ptr + lin, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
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
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (batch, self.num_groups)
        _where_nan_group_norm_kernel[grid](
            x, out,
            channels, self.num_groups, height, width, self.eps,
            BLOCK=BLOCK,
        )
        return out
