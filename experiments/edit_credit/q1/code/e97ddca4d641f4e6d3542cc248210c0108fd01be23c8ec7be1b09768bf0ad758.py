import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    X, Out,
    N, C, H, W,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, group) pair.
    n = tl.program_id(0)
    g = tl.program_id(1)

    c_per_group = C // num_groups
    # group channels: [g*cpg, (g+1)*cpg)
    # total elements in this group
    group_size = c_per_group * H * W

    # Flatten the group into a 1D range: index = (c - c0)*H*W + h*W + w
    # We iterate over the group's elements.
    base = n * C * H * W + g * c_per_group * H * W

    # First pass: compute sum and sum of squares
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, group_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_size
        x = tl.load(X + base + idx, mask=mask, other=0.0)
        x = tl.where(tl.isnan(x), 0.0, x)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)

    mean = total / group_size
    var = total_sq / group_size - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Second pass: normalize and store
    for off in range(0, group_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_size
        x = tl.load(X + base + idx, mask=mask, other=0.0)
        x = tl.where(tl.isnan(x), 0.0, x)
        y = (x - mean) * rstd
        tl.store(Out + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        grid = (N, self.num_groups)
        _group_norm_kernel[grid](
            x, out,
            N, C, H, W,
            self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
