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
    KW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ow = tl.program_id(0)
    nch = tl.program_id(1)
    c = nch % C
    n = nch // C
    h = tl.program_id(2)

    offs = tl.arange(0, BLOCK)
    kh = offs // KW
    kw = offs % KW

    sh = (ow * BW - (BW - 1)).to(tl.int32)
    sr = (h * BH - (BH - 1)).to(tl.int32)

    xbase = X + ((n * C + c).to(tl.int64) * H + sr) * W + sh
    valid = (offs < KH * KW) & (kh < BH) & (kw < BW)
    ptrs = xbase + (kh.to(tl.int32) * W + kw.to(tl.int32))
    vals = tl.load(ptrs, mask=valid, other=float('-inf'))

    m = tl.max(vals)
    # LeakyReLU with negative_slope = 0.01
    m = tl.where(m < 0, NEG_SLOPE * m, m)
    # ELU with alpha = 1.0
    m = tl.where(m < 0, ALPHA * (tl.exp(m) - 1.0), m)

    obase = OUT + ((n * C + c).to(tl.int64) * OH + h) * OW + ow
    tl.store(obase, m)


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

        nch = N * C
        # Constant power-of-two window tile, a multiple of KH*KW, covering the pool window.
        KKW = kh * kw
        BLOCK = 1
        while BLOCK < KKW:
            BLOCK *= 2
        while BLOCK % KKW != 0:
            BLOCK *= 2

        grid = (OW, nch, OH)
        _maxpool_leaky_elu_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            bh, bw,
            0.01, 1.0, kw, BLOCK,
        )
        return out
