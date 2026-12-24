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
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    tile_id = tl.program_id(3)

    ntiles = tl.num_programs(3)
    per_tile = tl.programs_per_tile(3)

    ow0 = tile_id * per_tile
    n_ow = OW - ow0
    if n_ow < 0:
        n_ow = 0

    x_base = X + (pid_n * C + pid_c).to(tl.int64) * H * W
    offs = tl.arange(0, KH * KW)
    kh = offs // KW
    kw = offs % KW

    out_off = (pid_n * C + pid_c).to(tl.int64) * OH * OW + pid_h * OW

    t = 0
    while t < n_ow:
        ow = ow0 + t
        sh = (pid_h * BH - (BH - 1)).to(tl.int32)
        sw = (ow * BW - (BW - 1)).to(tl.int32)

        wh = sh + kh
        ww = sw + kw
        base = x_base + wh * W + ww
        mask = (wh >= 0) & (wh < H) & (ww >= 0) & (ww < W)

        vals = tl.load(base, mask=mask, other=float('-inf'))
        m = tl.max(vals)

        # LeakyReLU with negative_slope = 0.01
        m = tl.where(m < 0, 0.01 * m, m)
        # ELU with alpha = 1.0
        m = tl.where(m < 0, tl.exp(m) - 1.0, m)

        tl.atomic_max(OUT + out_off + ow, m)
        t += 1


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
        out.fill_(float('-inf'))

        # grid0=N, grid1=C, grid2=OH, grid3=tile count -> total programs <= 65535
        tiles = max(1, min(OW, 65535 // (N * C * OH)))
        grid = (N, C, OH, tiles)
        _maxpool_leaky_elu_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            bh, bw,
            kh, kw,
        )
        return out
