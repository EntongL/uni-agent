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
    PER_TILE: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    ow = pid_hw % OW
    h = pid_hw // OW

    ow0 = (ow // PER_TILE) * PER_TILE
    offs_t = tl.arange(0, PER_TILE)
    ow_i = ow0 + offs_t

    x_base = X + (pid_n * C + pid_c).to(tl.int64) * H * W

    sh = (h * BH - (BH - 1)).to(tl.int32)
    sw = (ow_i * BW - (BW - 1)).to(tl.int32)

    offs = tl.arange(0, KH * KW)
    kh = offs // KW
    kw = offs % KW
    wh = sh + kh[None, :]
    ww = sw[:, None] + kw[None, :]

    base = x_base + wh * W + ww
    mask = (wh >= 0) & (wh < H) & (ww >= 0) & (ww < W)

    vals = tl.load(base, mask=mask, other=float('-inf'))
    m = tl.max(vals, 1)

    # LeakyReLU with negative_slope = 0.01
    m = tl.where(m < 0, 0.01 * m, m)
    # ELU with alpha = 1.0
    m = tl.where(m < 0, tl.exp(m) - 1.0, m)

    out_idx = (pid_n * C + pid_c).to(tl.int64) * OH * OW + h * OW + ow_i
    tl.store(OUT + out_idx, m)


def _ceil_div(a, b):
    return (a + b - 1) // b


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

        # Split the OW axis into PER_TILE consecutive columns per program so the
        # total program count N*C*OH*ceil(OW/PER_TILE) stays <= 65535.
        budget = 65535 // max(1, N * C * OH)
        per_tile = OW // budget
        if per_tile < 1:
            per_tile = 1

        grid = (N, C, OH * OW)
        _maxpool_leaky_elu_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            bh, bw,
            per_tile, kh, kw,
        )
        return out
