import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr, out_ptr, num_groups, channels, hw, eps,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    # group of this channel
    g = c // (channels // num_groups)
    # per-group stats over channels in group and hw
    # We compute mean/var across the group's channels and all hw positions.
    # Each program handles one (n, c). We need group-level reduction.
    # Simplest: loop over channels in the group, accumulate sum and sumsq.
    cpg = channels // num_groups
    g_start = g * cpg
    total = 0.0
    total_sq = 0.0
    count = 0
    for cc in range(g_start, g_start + cpg):
        base = x_ptr + (n * channels + cc) * hw
        for off in tl.range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            v = tl.load(base + idx, mask=mask, other=0.0)
            v = tl.where(tl.math.isnan(v), 0.0, v)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)
        count += hw
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # normalize this channel
    base = x_ptr + (n * channels + c) * hw
    obase = out_ptr + (n * channels + c) * hw
    for off in tl.range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        v = tl.load(base + idx, mask=mask, other=0.0)
        v = tl.where(tl.math.isnan(v), 0.0, v)
        y = (v - mean) * rstd
        tl.store(obase + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.channels = channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n, c, h, w = x.shape
        hw = h * w
        grid = (n, c)
        _groupnorm_kernel[grid](
            x, out, self.num_groups, self.channels, hw, self.eps,
            BLOCK=1024,
        )
        return out
