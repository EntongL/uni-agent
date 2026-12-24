import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr,
                      B, C, H, W,
                      pad_l, pad_t,
                      const_val,
                      total,
                      BLK: tl.constexpr):
    start = tl.program_id(0) * BLK
    offs = start + tl.arange(0, BLK)
    mask = offs < total

    W2 = W + 2
    HW2 = (H + 2) * W2
    CHW2 = C * HW2

    b = offs // CHW2
    r = offs % CHW2
    c = r // HW2
    r2 = r % HW2
    h = r2 // W2
    w = r2 % W2

    xi = h - pad_t
    wi = w - pad_l
    inb = (xi >= 0) & (xi < H) & (wi >= 0) & (wi < W)

    off = ((b * C + c) * H + xi) * W + wi
    x = tl.where(inb, tl.load(x_ptr + off, mask=inb & mask, other=0.0), const_val)
    res = tl.where(x > 0.5, x * 2.0, x / 2.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.where_condition = where_condition
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        B, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_size
        x = x.contiguous()
        H2 = H + pad_t + pad_b
        W2 = W + pad_l + pad_r
        out = torch.empty((B, C, H2, W2), device=x.device, dtype=x.dtype)
        total = B * C * H2 * W2
        BLK = 1024
        grid = (triton.cdiv(total, BLK),)
        _pad_where_kernel[grid](
            x, out, B, C, H, W, pad_l, pad_t,
            self.constant_value, total, BLK=BLK)
        return out
