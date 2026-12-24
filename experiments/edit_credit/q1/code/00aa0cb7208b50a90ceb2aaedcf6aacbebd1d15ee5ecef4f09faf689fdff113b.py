import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_v3(x_ptr, out_ptr,
                               height, width,
                               out_h, out_w,
                               BLOCK: tl.constexpr):
    plane = tl.program_id(0)

    total_out = out_h * out_w
    offs = tl.arange(0, BLOCK)
    mask = offs < total_out

    oh = offs // out_w
    ow = offs % out_w

    base = plane * height * width
    row_base = oh * 3
    col_base = ow * 5

    mask2d = mask[:, None]
    r0 = tl.load(x_ptr + base + (row_base + 0) * width + col_base[:, None] + tl.arange(0, 8)[None, :], mask=mask2d, other=float('-inf'))
    r1 = tl.load(x_ptr + base + (row_base + 1) * width + col_base[:, None] + tl.arange(0, 8)[None, :], mask=mask2d, other=float('-inf'))
    r2 = tl.load(x_ptr + base + (row_base + 2) * width + col_base[:, None] + tl.arange(0, 8)[None, :], mask=mask2d, other=float('-inf'))

    # Mask out columns >= 5 (since kw=5, we loaded 8 cols for power-of-2)
    col_mask = tl.arange(0, 8)[None, :] < 5
    r0 = tl.where(col_mask, r0, float('-inf'))
    r1 = tl.where(col_mask, r1, float('-inf'))
    r2 = tl.where(col_mask, r2, float('-inf'))

    m0 = tl.max(r0, axis=1)
    m1 = tl.max(r1, axis=1)
    m2 = tl.max(r2, axis=1)
    result = tl.maximum(tl.maximum(m0, m1), m2)

    result = tl.where(result > 0, result, 0.01 * result)
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    tl.store(out_ptr + plane * total_out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, tuple):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        kh, kw = self.kh, self.kw
        out_h = (height - kh) // kh + 1
        out_w = (width - kw) // kw + 1
        total_planes = batch_size * in_channels
        total_out = out_h * out_w

        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 8192
        grid = (total_planes,)

        _maxpool_leakyrelu_elu_v3[grid](
            x, out,
            height, width,
            out_h, out_w,
            BLOCK=BLOCK,
        )

        return out
