import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_group_norm_kernel(
    x_ptr, out_ptr,
    num_channels, height, width,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    b = tl.program_id(0)
    g = tl.program_id(1)

    channels_per_group = num_channels // num_groups
    group_start = g * channels_per_group
    group_end = group_start + channels_per_group

    hw = height * width

    # First pass: compute mean and variance over the group.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = 0
    for c in range(group_start, group_end):
        base = (b * num_channels + c) * hw
        for off in range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            v = tl.log1p(v)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)
            count += tl.sum(mask.to(tl.float32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Second pass: normalize and store.
    for c in range(group_start, group_end):
        base = (b * num_channels + c) * hw
        for off in range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            v = tl.log1p(v)
            y = (v - mean) * rstd
            tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        grid = (batch_size, self.num_groups)
        _log1p_group_norm_kernel[grid](
            x, out,
            self.num_channels, height, width,
            self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
