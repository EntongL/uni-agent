import torch
import torch.nn as nn
import triton
import triton.language as tl

_DEG2RAD = tl.constexpr(0.017453292519943295)


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                        rows, x_h, x_w,
                        out_h, out_w,
                        pw1, ph1,
                        scale,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = rows * out_h * out_w
    mask = offs < total

    w = offs % out_w
    rem = offs // out_w
    h = rem % out_h
    bc = rem // out_h

    w_in = w - pw1
    h_in = h - ph1
    inside = (w_in >= 0) & (w_in < x_w) & (h_in >= 0) & (h_in < x_h)

    in_off = bc * x_h * x_w + h_in * x_w + w_in
    val = tl.load(x_ptr + in_off, mask=inside & mask, other=0.0)

    out = val * (_DEG2RAD * scale)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        b, c, h, w = x.shape
        out_h = h + self.pad_height_1 + self.pad_height_2
        out_w = w + self.pad_width_1 + self.pad_width_2
        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=x.dtype)

        rows = b * c
        BLOCK_SIZE = 256
        total = rows * out_h * out_w
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            rows, h, w,
            out_h, out_w,
            self.pad_width_1, self.pad_height_1,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
