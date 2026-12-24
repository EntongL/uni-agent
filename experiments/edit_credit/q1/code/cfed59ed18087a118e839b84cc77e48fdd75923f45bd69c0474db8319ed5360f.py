import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    X, O,
    N, C, H, W,
    HOUT, WOUT,
    pad_t, pad_b, pad_l, pad_r,
    NROW,
    BLOCK_R: tl.constexpr, BLOCK_W: tl.constexpr,
):
    r0 = tl.program_id(0) * BLOCK_R
    col = tl.program_id(1)

    wsrc = col * WOUT - pad_l

    offs_r = tl.arange(0, BLOCK_R)
    offs_w = tl.arange(0, BLOCK_W)
    row_mask = offs_r < NROW

    flat = r0 + offs_r
    b = flat // (C * HOUT)
    rem = flat - b * (C * HOUT)
    c = rem // HOUT
    h = rem - c * HOUT

    hsrc = h - pad_t
    inrow = (hsrc >= 0) & (hsrc < H)

    wsrcw = wsrc + offs_w
    incol = (wsrcw >= 0) & (wsrcw < W)
    valid = row_mask & inrow & incol

    src = b * (C * H * W) + c * (H * W) + hsrc * W + wsrcw
    x = tl.load(X + src, mask=valid, other=0.0)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    s = tl.where(valid, s, 0.0)

    dst = b * (C * HOUT * WOUT) + c * (HOUT * WOUT) + h * WOUT + offs_w
    tl.store(O + dst, s, mask=row_mask & (offs_w < WOUT))


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.value
        HOUT = H + pad_t + pad_b
        WOUT = W + pad_l + pad_r
        NROW = N * C * HOUT
        o = torch.empty((N, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

        WOUTP = triton.next_power_of_2(WOUT)
        maxcol = (WOUTP - 1) // WOUT + 1
        if maxcol > 16:
            maxcol = 16
        target = 50000
        while maxcol > 1 and NROW // maxcol > target:
            maxcol //= 2
        maxrow = triton.cdiv(NROW, maxcol)
        BLOCK_R = triton.next_power_of_2(maxrow)
        if BLOCK_R > 128:
            BLOCK_R = 128
        nrb = triton.cdiv(NROW, BLOCK_R)
        grid = (nrb, maxcol)
        _pad_sign_kernel[grid](
            x, o,
            N, C, H, W,
            HOUT, WOUT,
            pad_t, pad_b, pad_l, pad_r,
            NROW,
            BLOCK_R=BLOCK_R, BLOCK_W=WOUTP,
        )
        return o
