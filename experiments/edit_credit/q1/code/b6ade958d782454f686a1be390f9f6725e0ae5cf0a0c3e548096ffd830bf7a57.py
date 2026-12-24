import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    X, OUT,
    C, H, W, OH, OW,
    BH, BW,
    NEG_SLOPE: tl.constexpr,
    ALPHA: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    KKW: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0)
    n = row // (C * OH)
    cc = row % (C * OH)
    h = cc // C
    c = cc % C

    r0 = h * BH - (BH - 1)
    ow0 = tl.program_id(1) * T
    offs = tl.arange(0, T)
    ow = ow0 + offs
    sh = ow * BW - (BW - 1)

    wm = (offs < T) & (ow < OW)

    kidx = tl.arange(0, KKW)
    kh = kidx // KW
    kw = kidx % KW
    kmask = (kh < BH) & (kw < BW)

    xb = X + ((n * C + c).to(tl.int64) * H + r0.to(tl.int32)) * W + sh
    # vals[k, t] = input at window offset k, output column t
    vals = tl.load(xb + (kh.to(tl.int32) * W + kw.to(tl.int32))[:, None] + sh[None, :],
                   mask=kmask[:, None] & wm[None, :], other=float('-inf'))
    m = tl.max(vals, 0)

    # LeakyReLU with negative_slope = 0.01
    m = tl.where(m < 0, NEG_SLOPE * m, m)
    # ELU with alpha = 1.0
    m = tl.where(m < 0, ALPHA * (tl.exp(m) - 1.0), m)

    obase = OUT + ((n * C + c).to(tl.int64) * OH + h) * OW + ow
    tl.store(obase, m, mask=wm)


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

        T = 256
        row_tiles = (OW + T - 1) // T
        # One program per output row (n, c, h) over B*C*OH, tiling the OW row.
        grid = (N * C * OH, row_tiles)
        _maxpool_leaky_elu_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            bh, bw,
            0.01, 1.0, kh, kw, kh * kw, T,
        )
        return out
