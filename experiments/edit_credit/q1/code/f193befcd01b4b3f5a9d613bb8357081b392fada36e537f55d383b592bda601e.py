import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_reduce_kernel(X, MV,
                          H, W, Cin, Hin, Win,
                          PL, PT, PR, PB, eps,
                          C: tl.constexpr):
    row = tl.program_id(0)
    b = row // (H * W)
    rem = row - b * (H * W)
    h = rem // W
    w = rem - h * W

    ci = tl.arange(0, C)
    xi = tl.where(ci < C, ci, ci - PL)
    wi_in = w + PL + tl.arange(0, C)
    valid = (xi >= 0) & (xi < Cin) & (wi_in >= 0) & (wi_in < Win)

    xflat = ((b * Cin + xi) * Hin + h) * Win + wi_in
    x = tl.load(X + xflat, mask=valid, other=0.0)

    mean = tl.sum(x) / Cin
    xc = tl.where(valid, x - mean, 0.0)
    var = tl.sum(xc * xc) / Cin
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(MV + row * 2, mean)
    tl.store(MV + row * 2 + 1, rstd)


@triton.jit
def _pad_ln_store_kernel(X, MV, LN_W, LN_B, Y,
                         H, W, Cin, Hin, Win,
                         PL, PT, PR, PB,
                         C: tl.constexpr):
    i = tl.program_id(0)
    w = i % W
    t = i // W
    h = t % H
    b = t // H

    ci = tl.arange(0, C)
    xi = tl.where(ci < C, ci, ci - PL)
    wi_in = w + PL + tl.arange(0, C)
    valid = (xi >= 0) & (xi < Cin) & (wi_in >= 0) & (wi_in < Win)

    xflat = ((b * Cin + xi) * Hin + h) * Win + wi_in
    x = tl.load(X + xflat, mask=valid, other=0.0)

    mean = tl.load(MV + (b * H + h) * W + w)
    rstd = tl.load(MV + (b * H + h) * W + w + 1)
    cmod = ci % C
    wt = tl.load(LN_W + cmod, mask=ci < C, other=0.0)
    bt = tl.load(LN_B + cmod, mask=ci < C, other=0.0)
    y = x * wt * rstd + bt

    yflat = (i * C + ci)
    tl.store(Y + yflat, y, mask=valid & (ci < C))


@triton.jit
def _pad_fill_kernel(Y, H, W, PL, PT, PR, PB,
                     C: tl.constexpr):
    i = tl.program_id(0)
    w = i % W
    t = i // W
    h = t % H
    b = t // H

    ci = tl.arange(0, C)
    is_pad = ((w < PL) | (w >= W - PR)) & (ci < C)
    yflat = (i * C + ci)
    tl.store(Y + yflat, tl.zeros([C], tl.float32), mask=is_pad)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.register_buffer("weight", torch.ones(num_channels, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(num_channels, dtype=torch.float32))
        self.eps = 1e-5

    def forward(self, x):
        b, cin, hin, win = x.shape
        PL, PT, PR, PB = self.padding
        C = self.num_channels + PL + PR
        H = hin + PT + PB
        W = win + PL + PR
        x = x.contiguous()
        dev = x.device
        y = torch.empty((b, C, H, W), device=dev, dtype=x.dtype)
        mv = torch.empty((b * H * W, 2), device=dev, dtype=x.dtype)

        _pad_ln_reduce_kernel[(b * H * W,)](
            x, mv, H, W, cin, hin, win,
            PL, PT, PR, PB, self.eps, C=C)
        _pad_ln_store_kernel[(b * C * H * W,)](
            x, mv, self.weight, self.bias, y,
            H, W, cin, hin, win,
            PL, PT, PR, PB, C=C)
        _pad_fill_kernel[(b * C * H * W,)](
            y, H, W, PL, PT, PR, PB, C=C)
        return y
