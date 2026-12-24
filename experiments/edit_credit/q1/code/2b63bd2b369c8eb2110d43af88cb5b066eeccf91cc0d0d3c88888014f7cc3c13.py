import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad2d_kernel(X, Y,
                       N, C, H, W,          # input spatial/channel dims
                       OH, OW,              # output H, W
                       PH, PW,              # pad top (H), pad left (W)
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    oh_base = pid_h * BLOCK_H
    ow_base = pid_w * BLOCK_W

    oh_off = oh_base + tl.arange(0, BLOCK_H)
    ow_off = ow_base + tl.arange(0, BLOCK_W)

    # input coords
    ih = oh_off - PH
    iw = ow_off - PW

    valid_h = (ih >= 0) & (ih < H)
    valid_w = (iw >= 0) & (iw < W)
    valid = valid_h[:, None] & valid_w[None, :]

    # source pointer base for this n,c
    # x layout: (N, C, H, W) contiguous
    x_base = X + (pid_n * C + pid_c) * (H * W)
    y_base = Y + (pid_n * C + pid_c) * (OH * OW)

    # gather values; use 0 where invalid
    ihc = tl.where(valid_h, ih, 0)
    iwc = tl.where(valid_w, iw, 0)

    offs = ihc[:, None] * W + iwc[None, :]
    vals = tl.load(x_base + offs, mask=valid, other=0.0)

    yoffs = oh_off[:, None] * OW + ow_off[None, :]
    tl.store(y_base + yoffs, vals)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height):
        super().__init__()
        self.pad_width = int(pad_width)
        self.pad_height = int(pad_height)

    def forward(self, x):
        N, C, H, W = x.shape
        PW = self.pad_width
        PH = self.pad_height
        OH = H + 2 * PH
        OW = W + 2 * PW

        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (N, C, triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _zero_pad2d_kernel[grid](x, y, N, C, H, W, OH, OW, PH, PW,
                                 BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return y
