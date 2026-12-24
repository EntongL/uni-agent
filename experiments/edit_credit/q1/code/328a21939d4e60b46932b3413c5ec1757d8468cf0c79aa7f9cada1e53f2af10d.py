import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_group_norm_kernel(
    x_ptr, y_ptr, bias_ptr, out_ptr,
    num_channels, num_groups, hw, eps,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel)
    batch = pid // num_channels
    channel = pid % num_channels

    # group index for this channel
    group = channel // (num_channels // num_groups)

    # compute mean and variance over the group's channels for this batch
    # group channels: [group_start, group_end)
    channels_per_group = num_channels // num_groups
    group_start = group * channels_per_group

    sum_val = tl.zeros((), dtype=tl.float32)
    sum_sq = tl.zeros((), dtype=tl.float32)
    count = 0

    for c in range(group_start, group_start + channels_per_group):
        base = (batch * num_channels + c) * hw
        for off in range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            xv = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            yv = tl.load(y_ptr + base + idx, mask=mask, other=0.0)
            m = (xv > 0.5) | (yv > 0.5)
            v = m.to(tl.float32)
            sum_val += tl.sum(v)
            sum_sq += tl.sum(v * v)
            count += tl.sum(mask.to(tl.float32))

    mean = sum_val / count
    var = sum_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # now compute output for this channel
    base = (batch * num_channels + channel) * hw
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        xv = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        yv = tl.load(y_ptr + base + idx, mask=mask, other=0.0)
        m = (xv > 0.5) | (yv > 0.5)
        v = m.to(tl.float32)
        normed = (v - mean) * rstd
        if HAS_BIAS:
            b = tl.load(bias_ptr + channel)
            normed = normed + b
        tl.store(out_ptr + base + idx, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps, bias):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.bias = nn.Parameter(torch.randn(num_channels)) if bias else None

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        batch_size = x.shape[0]
        num_channels = self.num_channels
        hw = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        grid = (batch_size * num_channels,)
        _logical_or_group_norm_kernel[grid](
            x, y, self.bias, out,
            num_channels, self.num_groups, hw, self.eps,
            HAS_BIAS=self.bias is not None,
            BLOCK=1024,
        )
        return out
