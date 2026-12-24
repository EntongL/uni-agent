import torch
import torch.nn as nn
import triton
import triton.language as tl


def _as_int(v):
    try:
        return int(v)
    except Exception:
        return int(v.item())


@triton.jit
def _probe_kernel(x_ptr, out_ptr,
                  C, H, W, SH, SW,
                  KHW: tl.constexpr,
                  BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    pw = tl.program_id(2)

    offs_h = tl.arange(0, BLOCK_H)
    hmask = offs_h < SH

    # NO roll: read x[n, c, h, pw] for the top-left (i=0) window element
    val = tl.load(x_ptr + (n * C + c) * H * W + offs_h * W + pw, mask=hmask, other=0.0)

    o_base = out_ptr + n * (C * KHW * SH * SW) + c * (KHW * SH * SW)
    dst = o_base + offs_h * SW + pw
    tl.store(dst, val, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = _as_int(shift_amount)
        self.batch_size = _as_int(batch_size)
        self.input_channels = _as_int(input_channels)
        self.kernel_size = (_as_int(kernel_size[0]), _as_int(kernel_size[1]))
        self.height = _as_int(height)
        self.width = _as_int(width)

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        KHW = kh * kw
        SH = H - kh + 1
        SW = W - kw + 1

        out = torch.empty((N, C * KHW, SH * SW), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        grid = (N, C, SW)
        _probe_kernel[grid](
            x, out, C, H, W, SH, SW,
            KHW=KHW,
            BLOCK_H=BLOCK_H,
        )
        return out
