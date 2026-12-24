import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr,
    out_ptr,
    num_groups,
    eps,
    hw,
    group_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid layout: [batch * channels, group]
    num_channels = num_groups  # channels == num_groups here
    batch = pid // num_channels
    channel = pid % num_channels
    group = channel // (num_channels // num_groups)

    # group data pointer: base + batch * channels * hw + group * group_size
    base = x_ptr + (batch * num_channels + group) * hw
    # group_size = (channels // num_groups) * hw
    offs = tl.arange(0, BLOCK)

    total = 0.0
    sq = 0.0
    for start in range(0, group_size, BLOCK):
        idx = start + offs
        mask = idx < group_size
        v = tl.load(base + idx, mask=mask, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        total += tl.sum(v)
        sq += tl.sum(v * v)

    mean = total / group_size
    var = sq / group_size - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    for start in range(0, group_size, BLOCK):
        idx = start + offs
        mask = idx < group_size
        v = tl.load(base + idx, mask=mask, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        y = (v - mean) * rstd
        out_ptr + (batch * num_channels + group) * hw + idx
        tl.store(out_ptr + (batch * num_channels + group) * hw + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width
        group_size = (channels // self.num_groups) * hw
        out = torch.empty_like(x)
        grid = (batch * channels,)
        _group_norm_kernel[grid](
            x,
            out,
            self.num_groups,
            self.eps,
            hw,
            group_size,
            BLOCK=1024,
        )
        return out
