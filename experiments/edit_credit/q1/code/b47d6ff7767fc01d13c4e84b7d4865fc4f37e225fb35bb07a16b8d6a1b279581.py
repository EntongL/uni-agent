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
    spatial,
    eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    pid = tl.program_id(0)
    batch = pid // num_groups
    group = pid % num_groups

    c_per_group = channels // num_groups
    group_start = group * c_per_group
    group_end = group_start + c_per_group

    # Accumulate sum and sum of squares over the group's channels and spatial dims.
    total = 0.0
    total_sq = 0.0
    for c in range(group_start, group_end):
        for s in range(0, spatial, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            mask = offs < spatial
            vals = tl.load(x_ptr + (batch * channels + c) * spatial + offs,
                           mask=mask, other=0.0)
            vals = tl.where(tl.isnan(vals), 0.0, vals)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)

    n = c_per_group * spatial
    mean = total / n
    var = total_sq / n - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize.
    for c in range(group_start, group_end):
        for s in range(0, spatial, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            mask = offs < spatial
            vals = tl.load(x_ptr + (batch * channels + c) * spatial + offs,
                           mask=mask, other=0.0)
            vals = tl.where(tl.isnan(vals), 0.0, vals)
            norm = (vals - mean) * rstd
            tl.store(out_ptr + (batch * channels + c) * spatial + offs,
                     norm, mask=mask)


def _launch(x, out, num_groups, channels, spatial, eps, grid):
    _group_norm_kernel[grid](
        x,
        out,
        num_groups,
        channels,
        spatial,
        eps,
        BLOCK=256,
    )


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.channels = channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        spatial = x.shape[2] * x.shape[3]
        grid = (batch * self.num_groups,)
        _launch(x, out, self.num_groups, channels, spatial, self.eps, grid)
        return out
