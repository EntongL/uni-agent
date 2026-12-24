import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, Y,
                     B, C, H, W, OH, OW,
                     BL, BR, BT, BB,
                     TH: tl.constexpr, TW: tl.constexpr):
    pid0 = tl.program_id(0)
    num_progs = tl.num_programs(0)

    total_h = (OH + TH - 1) // TH
    total_w = (OW + TW - 1) // TW
    total_tiles = B * C * total_h * total_w

    for idx in range(pid0, total_tiles, num_progs):
        tw = total_w
        r = idx
        p_w = r % tw
        r = r // tw
        p_h = r % total_h
        r = r // total_h
        p_c = r % C
        p_b = r // C

        oh0 = p_h * TH
        ow0 = p_w * TW

        oh = oh0 + tl.arange(0, TH)  # (TH,)
        ow = ow0 + tl.arange(0, TW)  # (TW,)

        ih = oh - BT  # (TH,)
        iw = ow - BL  # (TW,)

        valid_h = (ih >= 0) & (ih < H) & (oh < OH)  # (TH,)
        valid_w = (iw >= 0) & (iw < W) & (ow < OW)  # (TW,)

        base = (p_b * C + p_c) * H * W
        off = ih[:, None] * W + iw[None, :]
        mask = valid_h[:, None] & valid_w[None, :]
        xval = tl.load(X + base + off, mask=mask, other=0.0)

        s = tl.where(xval > 0, 1.0, tl.where(xval < 0, -1.0, 0.0))

        ybase = (p_b * C + p_c) * OH * OW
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
        _pad_sign_kernel[(256,)](
            x, out,
            B, C, H, W, OH, OW,
            BL, BR, BT, BB,
            TH=TH, TW=TW,
        )
        return out
