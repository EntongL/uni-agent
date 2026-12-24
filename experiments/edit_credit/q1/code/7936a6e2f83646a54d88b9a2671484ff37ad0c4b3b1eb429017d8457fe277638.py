import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_to_zero_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.where(tl.isnan(x), 0.0, x)
    tl.store(x_ptr + offs, x, mask=mask)


@triton.jit
def _group_norm_kernel(x_ptr, num_groups, channels, hw, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) slice.
    pid = tl.program_id(0)
    channel = pid % channels
    batch = pid // channels
    group = channel // (channels // num_groups)

    base = x_ptr + batch * channels * hw + channel * hw
    # Compute mean and variance over the whole channel (hw elements).
    total = 0.0
    total_sq = 0.0
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        x = tl.load(base + offs, mask=mask, other=0.0)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    mean = total / hw
    var = total_sq / hw - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # Normalize in place.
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
        n_elements = x.numel()
        _nan_to_zero_kernel[(1024,)](x, n_elements, BLOCK=1024)
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        _group_norm_kernel[(batch * channels,)](
            x, self.num_groups, channels, hw, self.eps, BLOCK=1024
        )
        return x
