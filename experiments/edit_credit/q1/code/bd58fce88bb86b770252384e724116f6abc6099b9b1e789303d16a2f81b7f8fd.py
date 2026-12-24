import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, BIAS, W, Y,
                            B, C, H, Wd,
                            BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    nW = Wd // BLOCK_W
    pid_cw = pid % nW
    pid_bh = pid // nW
    pid_w = pid_cw % nW
    pid_h = pid_cw // nW
    pid_b = pid_bh % B
    pid_c = pid_bh // B

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    rh = h0 + tl.arange(0, BLOCK_H)
    rw = w0 + tl.arange(0, BLOCK_W)

    xptr = X + ((pid_b * C + pid_c) * H + rh[:, None]) * Wd + rw[None, :]
    x = tl.load(xptr)

    w = tl.load(W)
    x = tl.where(x > 0, x, x * w)

    keep = rh[:, None] >= rw[None, :]
    x = tl.where(keep, x, 0.0)

    bptr = BIAS + pid_c
    bias = tl.load(bptr)
    x = x + bias

    yptr = Y + ((pid_b * C + pid_c) * H + rh[:, None]) * Wd + rw[None, :]
    tl.store(yptr, x)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, Wd = x.shape
        y = torch.empty_like(x)
        BLOCK_H = 32
        BLOCK_W = 32
        nH = (H + BLOCK_H - 1) // BLOCK_H
        nW = (Wd + BLOCK_W - 1) // BLOCK_W
        grid = (B * C * nH * nW,)
        _prelu_tril_bias_kernel[grid](
            x, self.bias, self.prelu.weight, y,
            B, C, H, Wd,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return y
