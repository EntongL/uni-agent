import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_channels, num_groups, hw,
    eps,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    b = tl.program_id(0)
    g = tl.program_id(1)

    channels_per_group = num_channels // num_groups
    c_start = g * channels_per_group
    c_end = c_start + channels_per_group

    # Compute mean and variance over the group's channels * hw.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for c in range(c_start, c_end):
        offs = tl.arange(0, BLOCK_HW)
        mask = offs < hw
        vals = tl.load(x_ptr + (b * num_channels + c) * hw + offs, mask=mask, other=0.0)
        s = tl.sign(vals)
        total += tl.sum(s)
        total_sq += tl.sum(s * s)

    count = channels_per_group * hw
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Write normalized output.
    for c in range(c_start, c_end):
        offs = tl.arange(0, BLOCK_HW)
        mask = offs < hw
        vals = tl.load(x_ptr + (b * num_channels + c) * hw + offs, mask=mask, other=0.0)
        s = tl.sign(vals)
        w = tl.load(weight_ptr + c)
        bcast = tl.load(bias_ptr + c)
        y = (s - mean) * rstd * w + bcast
        tl.store(out_ptr + (b * num_channels + c) * hw + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.sign = nn.Parameter(torch.tensor([1.0]), requires_grad=False)
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.num_channels = num_channels
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        hw = x.shape[2] * x.shape[3]
        BLOCK_HW = 1024
        grid = (batch, self.num_groups)
        _groupnorm_kernel[grid](
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            out,
            self.num_channels,
            self.num_groups,
            hw,
            self.group_norm.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out * self.sign
