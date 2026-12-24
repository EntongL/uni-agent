import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, Y,
                     B, C, H, W, OH, OW,
                     BL, BR, BT, BB,
                     TH: tl.constexpr, TW: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    oh0 = pid_h * TH
    ow0 = pid_w * TW

    # 2D tile of output coords
    oh = oh0 + tl.arange(0, TH)  # (TH,)
    ow = ow0 + tl.arange(0, TW)  # (TW,)

    # input coordinates
    ih = oh - BT  # (TH,)
    iw = ow - BL  # (TW,)

    valid_h = (ih >= 0) & (ih < H) & (oh < OH)  # (TH,)
    valid_w = (iw >= 0) & (iw < W) & (ow < OW)  # (TW,)

    base = (pid_b * C + pid_c) * H * W
    # (TH, TW) offsets
    off = ih[:, None] * W + iw[None, :]
    mask = valid_h[:, None] & valid_w[None, :]
    xval = tl.load(X + base + off, mask=mask, other=0.0)

    s = tl.where(xval > 0, 1.0, tl.where(xval < 0, -1.0, 0.0))

    # output 2D offsets
    ybase = (pid_b * C + pid_c) * OH * OW
    yoff = oh[:, None] * OW + ow[None, :]
    ymask = (oh < OH)[:, None] & (ow < OW)[None, :]
    tl.store(Y + ybase + yoff, s, mask=ymask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
        # pad order for F.pad on (B,C,H,W): (left, right, top, bottom)
        self.pad_left = value[0]
        self.pad_right = value[1]
        self.pad_top = value[2]
        self.pad_bottom = value[3]

    def forward(self, x):
        B, C, H, W = x.shape
        BL = self.pad_left
        BR = self.pad_right
        BT = self.pad_top
        BB = self.pad_bottom
        OH = H + BT + BB
        OW = W + BL + BR

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        TH = 8
        TW = 8
        grid = (C, B, (OH + TH - 1) // TH, (OW + TW - 1) // TW)
        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            BL, BR, BT, BB,
            TH=TH, TW=TW,
        )
        return out
