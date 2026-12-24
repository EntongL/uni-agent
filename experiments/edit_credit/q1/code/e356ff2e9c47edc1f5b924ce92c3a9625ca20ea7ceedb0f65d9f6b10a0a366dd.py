import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                                num_channels, num_groups, hw, eps,
                                TILE: tl.constexpr):
    pid = tl.program_id(0)
    g = pid % num_groups
    n = pid // num_groups

    c_per_group = num_channels // num_groups
    c_start = g * c_per_group

    # Base offset for this batch and group's first channel
    base = n * num_channels * hw + c_start * hw
    total = c_per_group * hw

    # Load the entire group at once
    idx = tl.arange(0, TILE)
    mask = idx < total
    vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)

    # Compute mean
    mean = tl.sum(vals) / total

    # Compute variance using centered values for numerical stability
    centered = vals - mean
    var = tl.sum(centered * centered) / total
    rstd = tl.math.rsqrt(var + eps)

    # Normalize, apply weight/bias, then remainder
    c_idx = c_start + idx // hw
    w = tl.load(weight_ptr + c_idx, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(bias_ptr + c_idx, mask=mask, other=0.0).to(tl.float32)
    normalized = centered * rstd * w + b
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
            TILE=1024,
        )
        return out
