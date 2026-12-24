import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    X, OUT,
    C, H, W, OH, OW,
    BH, BW,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    ow = tl.program_id(2)

    ntiles = tl.num_programs(0)
    per_tile = tl.programs_per_tile(0)
    tile = tl.program_id(0)
    base = tile * per_tile
    ntc = tl.num_programs(1) * tl.num_programs(2)

    sh = (ow * BW - (BW - 1)).to(tl.int32)
    offs = tl.arange(0, KH * KW)
    kh = offs // KW
    kw = offs % KW
    dcol = kw

    xcol = X + dcol
    ocol = OUT + dcol

    t = base
    while t < ntiles:
        # decompose t -> (h, c, n)
        r = t % OH
        h = r
        cc = t // OH
        c = cc % C
        n = cc // C

        xbase = xcol + ((n * C + c).to(tl.int64) * H + (h * BH - (BH - 1)).to(tl.int32)) * W + sh
        vals = tl.load(xbase, mask=(offs < KH * KW), other=float('-inf'))
        m = tl.max(vals)

        # LeakyReLU with negative_slope = 0.01
        m = tl.where(m < 0, 0.01 * m, m)
        # ELU with alpha = 1.0
        m = tl.where(m < 0, tl.exp(m) - 1.0, m)

        obase = ocol + ((n * C + c).to(tl.int64) * OH + h) * OW
        tl.store(obase, m)
        t += per_tile


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        # MaxPool2d default: stride = kernel_size, no padding
        bh, bw = kh, kw
        OH = (H - kh) // bh + 1
        OW = (W - kw) // bw + 1

        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        ntiles = N * C * OH
        # axis0 <= 65535, axis1=1, axis2=OW -> launch a 1D grid of OW programs,
        # each looping over all (n, c, h) tiles via tl.programs_per_tile.
        axis0 = min(65535, ntiles)
        grid = (axis0, 1, OW)
        _maxpool_leaky_elu_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            bh, bw,
            kh, kw,
        )
        return out
