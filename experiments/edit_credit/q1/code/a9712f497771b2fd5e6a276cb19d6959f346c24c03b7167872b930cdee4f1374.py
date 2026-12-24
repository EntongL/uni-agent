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
    # Each program handles one (batch, group) slice.
    # group size in channels = num_channels // num_groups
    batch = tl.program_id(0)
    group = tl.program_id(1)

    channels_per_group = num_channels // num_groups
    group_start = group * channels_per_group
    group_end = group_start + channels_per_group

    # Total elements in this group
    group_size = channels_per_group * height * width

    # First pass: compute sum and sum of squares over the group
    # Flatten the group into a 1D index space of size group_size
    # Element index i maps to:
    #   channel = group_start + i // (height * width)
    #   hw = i % (height * width)
    hw_size = height * width

    total = 0.0
    total_sq = 0.0
    for offset in range(0, group_size, BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < group_size
        ch = group_start + idx // hw_size
        hw = idx % hw_size
        # x is [batch, num_channels, height, width]
        addr = batch * num_channels * hw_size + ch * hw_size + hw
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0)
        vals = tl.log1p(vals)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / group_size
    var = total_sq / group_size - mean * mean
    rstd = tl.rsqrt(var + eps)

    # Second pass: normalize and store
    for offset in range(0, group_size, BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < group_size
        ch = group_start + idx // hw_size
        hw = idx % hw_size
        addr = batch * num_channels * hw_size + ch * hw_size + hw
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0)
        vals = tl.log1p(vals)
        normalized = (vals - mean) * rstd
        tl.store(out_ptr + addr, normalized, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        group_size = (self.num_channels // self.num_groups) * height * width
        BLOCK = 1024
        grid = (batch_size, self.num_groups)
        _log1p_group_norm_kernel[grid](
            x, out,
            self.num_channels, height, width,
            self.num_groups, self.eps,
            BLOCK=BLOCK,
        )
        return out
