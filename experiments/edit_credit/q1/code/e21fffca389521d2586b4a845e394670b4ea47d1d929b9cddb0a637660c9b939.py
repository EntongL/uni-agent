import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, y_ptr,
    N, C, H, W, OH, OW,
    pad_left, pad_right, pad_top, pad_bottom,
    div,
    BLOCK_SIZE: tl.constexpr,
):
    # y has shape (N, C, OH, OW); x has shape (N, C, H, W)
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OH * OW
    mask = off < total

    # unravel flat output index into (n, c, oh, ow)
    ow = off % OW
    tmp = off // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # map output coords back to input coords
    iw = ow - pad_left
    ih = oh - pad_top

    inb = mask & (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)

    base = ((n * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + base, mask=inb, other=0.0)

    # round to nearest multiple of div (torch.round = half-to-even)
    q = val / div
    fl = tl.floor(q)
    frac = q - fl
    r = tl.where(frac > 0.5, fl + 1.0,
                 tl.where(frac < 0.5, fl,
                          tl.where(fl % 2 == 0, fl, fl + 1.0)))
    out = r * div

    tl.store(y_ptr + off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        div = float(self.rounding_divisor)
        OH = H + pad_top + pad_bottom
        OW = W + pad_left + pad_right
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        total = N * C * OH * OW
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_round_kernel[grid](
            x, y,
            N, C, H, W, OH, OW,
            pad_left, pad_right, pad_top, pad_bottom,
            div,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
