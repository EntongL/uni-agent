import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr,
                      C, H, W,
                      TH: tl.constexpr, TW: tl.constexpr):
    # One program per (batch, channel). Each program walks a 2D block
    # (TH, TW) over the (H, W) spatial plane and computes
    #   out[c,h,w] = tanh(x[c, (h-1)%H, (w-2)%W])
    # Rolled source indices are computed with tl.where (NO signed modulo),
    # so they are exact regardless of how % handles negative values.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    base = (n * C + c) * (H * W)

    for h0 in tl.range(0, H, TH):
        for w0 in tl.range(0, W, TW):
            h = h0 + tl.arange(0, TH)
            w = w0 + tl.arange(0, TW)
            hmask = h < H
            wmask = w < W
            mask = hmask[:, None] & wmask[None, :]

            # (h-1) % H  with positive shift 1
            sh = tl.where(h == 0, H - 1, h - 1)
            # (w-2) % W  with positive shift 2
            sw = tl.where(w == 0, W - 2, tl.where(w == 1, W - 1, w - 2))

            src = base + sh[:, None] * W + sw[None, :]
            dst = base + h[:, None] * W + w[None, :]

            xval = tl.load(x_ptr + src, mask=mask)
            yval = tl.math.tanh(xval)
            tl.store(out_ptr + dst, yval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        # constexpr block sizes (no runtime min()); masked for any shape.
        TH = 16
        TW = 16
        _roll_tanh_kernel[(N * C,)](x, out, C, H, W, TH=TH, TW=TW)
        return out
