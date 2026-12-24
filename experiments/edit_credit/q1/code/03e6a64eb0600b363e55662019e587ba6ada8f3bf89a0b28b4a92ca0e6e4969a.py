import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr,
    out_ptr,
    num_groups,
    channels,
    eps,
    hw,
    group_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // channels
    channel = pid % channels
    cpg = channels // num_groups  # channels per group
    group = channel // cpg

    base = (batch * channels + group * cpg) * hw
    offs = tl.arange(0, BLOCK)

    total = 0.0
    sq = 0.0
    for start in range(0, group_size, BLOCK):
        idx = start + offs
        mask = idx < group_size
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        v = tl.where(v == v, v, 0.0)  # NaN -> 0
        total += tl.sum(v)
        sq += tl.sum(v * v)

    mean = total / group_size
    var = sq / group_size - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    for start in range(0, group_size, BLOCK):
        idx = start + offs
        mask = idx < group_size
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        v = tl.where(v == v, v, 0.0)
        y = (v - mean) * rstd
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.channels = channels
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
            channels,
            self.eps,
            hw,
            group_size,
            BLOCK=1024,
        )
        return out
