import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, N, H, W, BH: tl.constexpr, BW: tl.constexpr):
    n = tl.program_id(0) * (BH * BW) + tl.arange(0, BH * BW)
    mask = n < N
    bc = n // (H * W)
    rem = n % (H * W)
    hh = rem // W
    ww = rem % W
    src = (bc * H + (hh - 1) % H) * W + (ww - 2) % W
    vals = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + n, tl.math.tanh(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        b, c, h, w = x.shape
        bh, bw = h, w
        _roll_tanh_kernel[(b * c * h * w // (bh * bw),)](x, out, b * c * h * w, h, w, BH=bh, BW=bw)
        return out
