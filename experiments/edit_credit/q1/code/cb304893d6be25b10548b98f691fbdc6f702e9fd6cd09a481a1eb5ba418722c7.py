import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(
    x_ptr, y_ptr,
    B, C, H, W, OH, OW,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    n_h = tl.cdiv(OH, BLOCK_H)
    n_w = tl.cdiv(OW, BLOCK_W)
    h0 = pid_bh % n_h
    cb = pid_bh // n_h
    c = cb % C
    b = cb // C

    oh = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    ih = oh // scale
    iw = ow // scale

    mask = (oh[:, None] < OH) & (iw[None, :] < OW)
    x_base = x_ptr + (b * C + c) * H * W
    vals = tl.load(x_base + ih[:, None] * W + iw[None, :], mask=mask)
    vals = -vals

    y_base = y_ptr + (b * C + c) * OH * OW
    tl.store(y_base + oh[:, None] * OW + iw[None, :], vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.scale_factor
        OH = H * s
        OW = W * s
        y = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 32
        n_h = triton.cdiv(OH, BLOCK_H)
        n_w = triton.cdiv(OW, BLOCK_W)
        grid = (B * C * n_h, n_w)
        _upsample_neg_kernel[grid](
            x, y, B, C, H, W, OH, OW, s,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return y
