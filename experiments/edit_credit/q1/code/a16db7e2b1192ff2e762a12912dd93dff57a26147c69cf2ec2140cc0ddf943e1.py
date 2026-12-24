import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fuse_kernel(
    X, OUT,
    N, C, H, W, Hout, Wout,
    KH, KW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C * Hout * Wout)
    rem = pid % (C * Hout * Wout)
    c = rem // (Hout * Wout)
    rem2 = rem % (Hout * Wout)
    hi = rem2 // Wout
    wo = rem2 % Wout

    base = X + (n * C + c) * (H * W)

    offs_h = tl.arange(0, BLOCK_SIZE)
    offs_w = tl.arange(0, BLOCK_SIZE)
    mrow = offs_h < KH
    mcol = offs_w < KW

    # input at spatial (hi*KH + offs_h, wo*KW + offs_w)
    in2d = base + ((hi * KH + offs_h) * W + (wo * KW + offs_w))
    mask = mrow & mcol
    vals = tl.load(in2d, mask=mask, other=float("-inf"))
    mval = tl.max(vals)

    # LeakyReLU default negative_slope=0.01
    lr = tl.where(mval < 0.0, 0.01 * mval, mval)
    # ELU alpha=1.0: x if x>0 else alpha*(exp(x)-1)
    expv = tl.exp(lr)
    elu = tl.where(lr > 0.0, lr, expv - 1.0)

    out2d = OUT + (n * C + c) * (Hout * Wout) + (hi * Wout + wo)
    tl.store(out2d, elu)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        Hout = H // KH
        Wout = W // KW
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        grid = (N * C * Hout * Wout,)
        BLOCK_SIZE = 32
        _fuse_kernel[grid](x, out, N, C, H, W, Hout, Wout, KH, KW,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
