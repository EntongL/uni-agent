import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    X, O,
    N, C, H, W,
    pad_t, pad_b, pad_l, pad_r,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    HOUT = H + pad_t + pad_b
    WOUT = W + pad_l + pad_r
    CH = C * HOUT
    row = pid % CH
    b = pid // CH
    r = row - (b * C)

    c = r // HOUT
    h = r - (c * HOUT)

    hsrc = h - pad_t
    inrow = (hsrc >= 0) & (hsrc < H)

    offs_w = tl.arange(0, BLOCK_W)
    wsrc = offs_w - pad_l
    incol = (wsrc >= 0) & (wsrc < W)

    valid = inrow & incol

    src = b * (C * H * W) + c * (H * W) + hsrc * W + wsrc
    x = tl.load(X + src, mask=valid, other=0.0)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    s = tl.where(valid, s, 0.0)

    dst = b * (C * HOUT * WOUT) + c * (HOUT * WOUT) + h * WOUT + offs_w
    tl.store(O + dst, s, mask=offs_w < WOUT)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.value
        HOUT = H + pad_t + pad_b
        WOUT = W + pad_l + pad_r
        o = torch.empty((N, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(WOUT)
        BLOCK_H = 1
        grid = (N * C * HOUT, 1, 1)
        _pad_sign_kernel[grid](
            x, o,
            N, C, H, W,
            pad_t, pad_b, pad_l, pad_r,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return o
