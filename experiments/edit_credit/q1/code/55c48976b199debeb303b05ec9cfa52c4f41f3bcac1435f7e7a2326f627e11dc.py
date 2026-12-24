import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_remainder_kernel(
    X, W, B, OUT,
    N, C, H, Wd,
    CG,          # channels per group
    EPS,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)
    # global row index in the [N*CG, Wd] layout
    row = n * CG + g * tl.arange(0, CG)
    col = tl.arange(0, BLOCK)
    mask = col < Wd
    offs = row[:, None] * Wd + col[None, :]
    x = tl.load(X + offs, mask=mask[None, :], other=0.0)

    mean = tl.sum(x, axis=1) / Wd
    xm = x - mean[:, None]
    var = tl.sum(xm * xm, axis=1) / Wd
    rstd = tl.rsqrt(var + EPS)

    w = tl.load(W + row)
    b = tl.load(B + row)
    y = xm * (rstd[:, None] * w[:, None]) + b[:, None]

    # torch.remainder(y, 2.0) == y - 2.0*floor(y/2.0)  (dividend sign)
    yd = y / 2.0
    fl = tl.floor(yd)
    rem = y - 2.0 * fl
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
            N, C, H, Wd,
            CG, eps,
            BLOCK=BLOCK,
        )
        return out
