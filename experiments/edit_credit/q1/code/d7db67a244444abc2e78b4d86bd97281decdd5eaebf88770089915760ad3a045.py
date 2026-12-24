import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_clamp_kernel(x_ptr, y_ptr,
                      C, H, W,
                      pad_l, pad_r, pad_t, pad_b,
                      min_val, max_val, pad_val,
                      OUT_H, OUT_W,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    b = row // (C * OUT_H)
    rem = row % (C * OUT_H)
    c = rem // OUT_H
    out_h = rem % OUT_H

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < OUT_W

    # original coordinates
    oh = out_h - pad_t
    ow = cols - pad_l

    in_mask = mask & (oh >= 0) & (oh < H) & (ow >= 0) & (ow < W)

    src = x_ptr + ((b * C + c) * H + oh) * W + ow
    val = tl.load(src, mask=in_mask, other=pad_val)
    val = tl.minimum(tl.maximum(val, min_val), max_val)
    # out-of-bounds positions keep pad_val
    val = tl.where(in_mask, val, pad_val)

    dst = y_ptr + ((b * C + c) * OUT_H + out_h) * OUT_W + cols
    tl.store(dst, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = tuple(pad_size)
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_size
        OUT_H = H + pad_t + pad_b
        OUT_W = W + pad_l + pad_r

        y = torch.empty((B, C, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(OUT_W)
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024

        rows = B * C * OUT_H
        grid = (rows,)
        _pad_clamp_kernel[grid](
            x, y,
            C, H, W,
            pad_l, pad_r, pad_t, pad_b,
            self.min_val, self.max_val, self.padding_value,
            OUT_H, OUT_W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
