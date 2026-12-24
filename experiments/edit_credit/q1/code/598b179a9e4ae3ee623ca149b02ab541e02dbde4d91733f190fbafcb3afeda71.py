import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_ln_kernel(X, W, B, Y,
                        Bc, Cin, Hin, Win,
                        C, H, W,
                        PL, PT, PR, PB,
                        eps,
                        BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    c0 = tl.program_id(1)
    w0 = tl.program_id(2)

    b = row // (H * W)
    rem = row - b * (H * W)
    h = rem // W
    w = rem - h * W

    # inner channel / width tiles
    ci = c0 + tl.arange(0, BLOCK_C)
    wi = w0 + tl.arange(0, BLOCK_W)

    x_c = tl.where(c0 < C, c0, c0 - PL)
    x_w = tl.where(c0 < C, w0, 0)
    xci = x_c + tl.arange(0, BLOCK_C)
    xwi = x_w + tl.arange(0, BLOCK_W)
    xm = (xci < Cin) & (xwi < Win) & (xci < C) & (xwi < W)

    xp = ((b * Cin + xci) * Hin + h) * Win + xwi
    x = tl.load(X + xp, mask=xm[:, None] & xm[None, :], other=0.0)

    mean = tl.sum(x) / Cin
    xc = tl.where(xm[:, None] & xm[None, :], x - mean, 0.0)
    var = tl.sum(xc * xc) / Cin
    rstd = 1.0 / tl.sqrt(var + eps)

    yi = c0 + tl.arange(0, BLOCK_C)
    yw = tl.where(c0 < C, w0, 0) + tl.arange(0, BLOCK_W)
    ym = (yi < C) & (yw < W)

    cmod = yi % C
    wt = tl.load(W + cmod, mask=yi < C, other=0.0)
    bt = tl.load(B + cmod, mask=yi < C, other=0.0)
    y = x * (wt * rstd)[None, :] + bt[None, :]

    yp = ((b * C + cmod) * H + h) * W + yw
    tl.store(Y + yp, y, mask=ym[:, None] & ym[None, :])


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

        def grid(META):
            return (b * H * W, triton.cdiv(C, META["BLOCK_C"]), triton.cdiv(W, META["BLOCK_W"]))

        _zero_pad_ln_kernel[grid](
            x, self.weight, self.bias, y,
            b, cin, hin, win, C, H, W,
            PL, PT, PR, PB, self.eps,
            BLOCK_C=triton.next_power_of_2(C), BLOCK_W=triton.next_power_of_2(W),
        )
        return y
