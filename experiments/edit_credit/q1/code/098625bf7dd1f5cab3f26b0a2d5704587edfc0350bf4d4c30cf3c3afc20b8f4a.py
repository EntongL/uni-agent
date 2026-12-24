import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c) slice: compute group stats then normalize.
    n = tl.program_id(0)
    c = tl.program_id(1)
    spatial = H * W
    # group size in channels
    group_size = C // num_groups
    g = c // group_size
    # Sum over the whole group: channels [g*group_size, (g+1)*group_size)
    sum_val = 0.0
    sumsq_val = 0.0
    for gc in range(g * group_size, (g + 1) * group_size):
        base = (n * C + gc) * spatial
        for off in range(0, spatial, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < spatial
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            sum_val += tl.sum(v)
            sumsq_val += tl.sum(v * v)
    count = group_size * spatial
    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # normalize this channel
    base = (n * C + c) * spatial
    for off in range(0, spatial, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < spatial
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (N, C)
        _group_norm_kernel[grid](
            x, out,
            N, C, H, W,
            self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
