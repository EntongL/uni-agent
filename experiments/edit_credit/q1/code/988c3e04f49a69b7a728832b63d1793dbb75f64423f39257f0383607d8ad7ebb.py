import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(X, Out,
                    B, C, H, W,
                    H_out, W_out,
                    pad_val,
                    BLOCK_H: tl.constexpr,
                    BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    n_hblk = (H_out + BLOCK_H - 1) // BLOCK_H
    bc = pid_bh // n_hblk
    hb = pid_bh % n_hblk

    c = bc % C
    b = bc // C

    oh0 = hb * BLOCK_H
    ow0 = pid_w * BLOCK_W

    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)

    # interior coords in input space
    ih = oh - 1
    iw = ow - 1

    valid = (oh < H_out) & (ow < W_out)
    interior = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    # safe input coords
    ih_s = tl.where(interior, ih, 0)
    iw_s = tl.where(interior, iw, 0)

    # input pointer: X[b, c, ih, iw]
    xptr = X + ((b * C + c) * H + ih_s[:, None]) * W + iw_s[None, :]

    mask_load = valid[:, None] & interior[:, None]
    xval = tl.load(xptr, mask=mask_load, other=0.0)
    e = tl.exp(xval)

    val = tl.where(interior[:, None], e, tl.full((), pad_val, dtype=e.dtype))

    # output pointer: Out[b, c, oh, ow]
    optr = Out + ((b * C + c) * H_out + oh[:, None]) * W_out + ow[None, :]
    tl.store(optr, val, mask=valid[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        H_out = H + 2
        W_out = W + 2

        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16

        n_hblk = (H_out + BLOCK_H - 1) // BLOCK_H
        n_wblk = (W_out + BLOCK_W - 1) // BLOCK_W

        grid = (B * C * n_hblk, n_wblk)

        pv = float(self.padding_value)

        _exp_pad_kernel[grid](x, out,
                              B, C, H, W,
                              H_out, W_out,
                              pv,
                              BLOCK_H=BLOCK_H,
                              BLOCK_W=BLOCK_W)
        return out
