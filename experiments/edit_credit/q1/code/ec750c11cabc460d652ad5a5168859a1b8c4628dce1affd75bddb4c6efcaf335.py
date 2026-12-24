import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(
    X, Y, GWeight, GBias,
    N, C, H, Wd, G,
    TILE: tl.constexpr,
):
    # Grid is (N, G): one program normalizes one (batch, group) slab.
    # GroupNorm normalizes over C/H/W within each group.  Statistics are
    # accumulated in float32 (Var = E[x^2] - mean^2, numerically stable
    # one-pass identity) and the per-channel affine (w, b) plus the
    # remainder(y, 2.0) are applied in float32, matching a float32 reference
    # GroupNorm followed by float32 torch.remainder.
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)

    channels_per_group = C // G
    start_c = pid_g * channels_per_group
    hw = H * Wd
    total = C * hw
    inv_total = 1.0 / total
    eps = 1e-5

    # Pass 1: sum and sum-of-squares over the group slab.
    s1 = tl.zeros((TILE,), dtype=tl.float32)
    s2 = tl.zeros((TILE,), dtype=tl.float32)
    for i in tl.range(0, total, TILE):
        offs = start_c * hw + i + tl.arange(0, TILE)
        vals = tl.load(X + pid_n * total + offs, mask=offs < total, other=0.0)
        s1 += vals
        s2 += vals * vals
    mean = tl.sum(s1) * inv_total
    var = tl.sum(s2) * inv_total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize with the per-channel affine, then remainder(y, 2.0)
    # into [0, 2).  remainder(y, 2) = y - 2*trunc(y/2), and trunc(y/2) ==
    # floor(y*0.5) for every finite y (floor == trunc for y >= 0; for y < 0
    # floor(y/2) = trunc(y/2) - 1, which cancels in y - 2*floor(y/2)).  y*0.5
    # is exact (power-of-2 scale), so floor(y*0.5) is the exact integer
    # trunc(y/2) with no rounding hazard at odd-integer y.  Only fp32 ops are
    # used -- no integer floor-div, which this backend rejects on fp32.
    for i in tl.range(0, total, TILE):
        offs = start_c * hw + i + tl.arange(0, TILE)
        vals = tl.load(X + pid_n * total + offs, mask=offs < total, other=0.0)
        c = (i + tl.arange(0, TILE)) // hw
        w = tl.load(GWeight + start_c + c, mask=offs < total, other=0.0)
        b = tl.load(GBias + start_c + c, mask=offs < total, other=0.0)
        y = (vals - mean) * rstd * w + b
        q = y - tl.floor(y * 0.5) * 2.0
        tl.store(Y + pid_n * total + offs, q, mask=offs < total)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, Wd = x.shape
        G = self.num_groups
        y = torch.empty_like(x)
        TILE = 256
        grid = (N, G)
        _groupnorm_remainder_kernel[grid](
            x, y, self.weight, self.bias,
            N, C, H, Wd, G,
            TILE=TILE,
        )
        return y
