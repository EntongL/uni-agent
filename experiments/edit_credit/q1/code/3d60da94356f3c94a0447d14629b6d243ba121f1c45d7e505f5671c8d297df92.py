import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                                num_channels, num_groups, hw, eps):
    # Each program handles one (batch, group) slice.
    # x layout: [N, C, H, W], contiguous. Group g covers channels
    # [g * C // G, (g+1) * C // G).
    pid = tl.program_id(0)
    # grid = N * G
    g = pid % num_groups
    n = pid // num_groups

    c_per_group = num_channels // num_groups
    c_start = g * c_per_group
    c_end = (g + 1) * c_per_group

    # Base offset for this batch
    base = n * num_channels * hw

    # First pass: compute mean and variance over the group
    # The group has c_per_group * hw elements
    total = c_per_group * hw
    # Load in tiles
    acc_sum = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)
    TILE = 1024
    for off in range(0, total, TILE):
        idx = off + tl.arange(0, TILE)
        mask = idx < total
        # linear index within group -> channel and hw position
        # group elements are contiguous in memory: channels c_start..c_end-1, each of size hw
        # linear index i -> channel = c_start + i // hw, pos = i % hw
        # memory offset = base + (c_start + i // hw) * hw + i % hw
        # = base + i  (since it's contiguous)
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        acc_sum += tl.sum(vals)
        acc_sq += tl.sum(vals * vals)

    mean = acc_sum / total
    var = acc_sq / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Second pass: normalize, apply weight/bias, then remainder
    for off in range(0, total, TILE):
        idx = off + tl.arange(0, TILE)
        mask = idx < total
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        # channel index for weight/bias lookup
        c_idx = c_start + idx // hw
        w = tl.load(weight_ptr + c_idx, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + c_idx, mask=mask, other=0.0).to(tl.float32)
        normalized = (vals - mean) * rstd * w + b
        # torch.remainder(x, 2.0) = x - 2.0 * floor(x / 2.0)
        result = normalized - 2.0 * tl.math.floor(normalized / 2.0)
        tl.store(out_ptr + base + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
        self.num_channels = num_channels
        self.num_groups = num_groups

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        hw = H * W
        grid = (N * self.num_groups,)
        _groupnorm_remainder_kernel[grid](
            x, self.group_norm.weight, self.group_norm.bias, out,
            C, self.num_groups, hw, 1e-5,
        )
        return out
