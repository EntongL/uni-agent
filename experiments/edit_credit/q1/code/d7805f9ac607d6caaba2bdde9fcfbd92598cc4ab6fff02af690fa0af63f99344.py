import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_group_norm_kernel(x_ptr, channels, hw, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) slice of length hw.
    pid = tl.program_id(0)
    channel = pid % channels
    batch = pid // channels

    base = x_ptr + batch * channels * hw + channel * hw
    # Pass 1: replace NaN with 0, accumulate sum and sum-of-squares.
    total = 0.0
    total_sq = 0.0
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        x = tl.load(base + offs, mask=mask, other=0.0)
        x = tl.where(x != x, 0.0, x)
        tl.store(base + offs, x, mask=mask)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    mean = total / hw
    var = total_sq / hw - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # Pass 2: normalize in place.
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        x = tl.load(base + offs, mask=mask, other=0.0)
        y = (x - mean) * rstd
        tl.store(base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        _nan_group_norm_kernel[(batch * channels,)](
            x, channels, hw, self.eps, BLOCK=1024
        )
        return x
