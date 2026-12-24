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
def _roll_unfold_kernel(x_ptr, out_ptr,
                        C, H, W, SH, SW, kh, kw,
                        sh, sw,
                        KHW: tl.constexpr,
                        BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    pw = tl.program_id(2)

    offs_h = tl.arange(0, BLOCK_H)
    hmask = offs_h < SH

    # torch.roll(+shift) semantics: xr[j] = x[(j - shift) % dim]
    # use floor-safe modulo (add dim before % to avoid negative operands)
    rh = (offs_h + H - sh) % H
    rw = (pw + W - sw) % W

    # output channel is (c * KHW + i) for kernel position i (input channel outer)
    o_base = out_ptr + n * (C * KHW * SH * SW) + c * (KHW * SH * SW)
    x_base = x_ptr + (n * C + c) * H * W

    # loop over the kh*kw window, row-major (kh major, kw minor)
    for i in tl.static_range(KHW):
        kh_idx = i // kw
        kw_idx = i % kw
        src_h = (rh + kh_idx) % H
        src_w = (rw + kw_idx) % W
        val = tl.load(x_base + src_h * W + src_w, mask=hmask, other=0.0)
        dst = o_base + i * (SH * SW) + offs_h * SW + pw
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
        sh = self.shift_amount
        sw = self.shift_amount
        KHW = kh * kw
        SH = H - kh + 1
        SW = W - kw + 1

        out = torch.empty((N, C * KHW, SH * SW), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        grid = (N, C, SW)
        _roll_unfold_kernel[grid](
            x, out, C, H, W, SH, SW, kh, kw, sh, sw,
            KHW=KHW,
            BLOCK_H=BLOCK_H,
        )
        return out
