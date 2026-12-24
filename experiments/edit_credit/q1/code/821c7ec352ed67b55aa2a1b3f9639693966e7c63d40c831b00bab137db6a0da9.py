import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_ln_kernel(X, LN_W, LN_B, Y,
                        Bc, C, H, W, Cin, Hin, Win,
                        PL, PT, PR, PB,
                        eps,
                        BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    b = row // (H * W)
    rem = row - b * (H * W)
    h = rem // W
    w = rem - h * W

    ci = tl.arange(0, BLOCK_C)
    wi = tl.arange(0, BLOCK_W)

    # inner (pre-padding) coords for this output cell, 1D vectors per dim
    xi = tl.where(ci < C, ci, ci - PL)
    xi = tl.where(xi >= 0, xi, -1)
    wi_in = tl.where(ci < C, w + wi, -1)

    valid = (xi >= 0) & (xi < Cin) & (wi_in >= 0) & (wi_in < Win)

    # X [Bc, Cin, Hin, Win] flat
    xflat = ((b * Cin + xi) * Hin + h) * Win + wi_in
    x = tl.load(X + xflat, mask=valid, other=0.0)

    mean = tl.sum(x) / Cin
    xc = tl.where(valid, x - mean, 0.0)
    var = tl.sum(xc * xc) / Cin
    rstd = 1.0 / tl.sqrt(var + eps)

    cmod = ci % C
    wt = tl.load(LN_W + cmod, mask=ci < C, other=0.0)
    bt = tl.load(LN_B + cmod, mask=ci < C, other=0.0)
    y = x * wt * rstd + bt
    yflat = ((b * C + cmod) * H + h) * W + w + wi
    tl.store(Y + yflat, y, mask=valid & (ci < C) & (w + wi < W))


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
        y = torch.empty((b, C, H, W), device=x.device, dtype=x.dtype)
        grid = (b * H * W,)
        _zero_pad_ln_kernel[grid](
            x, self.weight, self.bias, y,
            b, C, H, W, cin, hin, win,
            PL, PT, PR, PB, self.eps,
            BLOCK_C=triton.next_power_of_2(C), BLOCK_W=triton.next_power_of_2(W),
        )
        return y
