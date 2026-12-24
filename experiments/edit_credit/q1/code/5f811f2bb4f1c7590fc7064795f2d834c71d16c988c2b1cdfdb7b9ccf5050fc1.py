import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_remainder_kernel(
    X, W, B, OUT,
    Wd,
    CG,          # channels per group
    EPS,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)
    # channel indices for this (batch, group)
    row = n * CG + g * tl.arange(0, CG)
    col = tl.arange(0, BLOCK)
    mask = col < Wd
    offs = row[:, None] * Wd + col[None, :]
    x = tl.load(X + offs, mask=mask[None, :], other=0.0)

    mean = tl.sum(x, axis=1) / Wd
    xm = x - mean[:, None]
    var = tl.sum(xm * xm, axis=1) / Wd
    rstd = tl.rsqrt(var + EPS)

    # nn.GroupNorm affine is PER-GROUP: weight/bias length == num_groups == g.
    w = tl.load(W + g)
    b = tl.load(B + g)
    y = xm * (rstd[:, None] * w) + b

    # torch.remainder(y, 2.0): integer multiple of 2.0, dividend-sign convention.
    yi = y.to(tl.int32)
    m = (yi % 2).to(tl.float32)
    rem = m + (y - yi)
    tl.store(OUT + offs, rem, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, Wd = x.shape
        CG = C // self.num_groups
        out = torch.empty_like(x)
        eps = self.eps
        W = self.group_norm.weight
        B = self.group_norm.bias

        BLOCK = triton.next_power_of_2(Wd)
        grid = (N, self.num_groups)
        _gn_remainder_kernel[grid](
            x, W, B, out,
            Wd,
            CG, eps,
            BLOCK=BLOCK,
        )
        return out
