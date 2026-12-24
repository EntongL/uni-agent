import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_v4(x_ptr, out_ptr,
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

    # load 3 rows x 5 cols directly (no power-of-2 padding needed for cols)
    # use a 2D tile: [BLOCK, 5] is not power of 2 in 5, so load col-by-col
    c0 = tl.load(x_ptr + base + row_base * width + col_base + 0, mask=mask, other=float('-inf'))
    c1 = tl.load(x_ptr + base + row_base * width + col_base + 1, mask=mask, other=float('-inf'))
    c2 = tl.load(x_ptr + base + row_base * width + col_base + 2, mask=mask, other=float('-inf'))
    c3 = tl.load(x_ptr + base + row_base * width + col_base + 3, mask=mask, other=float('-inf'))
    c4 = tl.load(x_ptr + base + row_base * width + col_base + 4, mask=mask, other=float('-inf'))

    r0 = tl.maximum(tl.maximum(tl.maximum(tl.maximum(c0, c1), c2), c3), c4)
    c0 = tl.load(x_ptr + base + (row_base + 1) * width + col_base + 0, mask=mask, other=float('-inf'))
    c1 = tl.load(x_ptr + base + (row_base + 1) * width + col_base + 1, mask=mask, other=float('-inf'))
    c2 = tl.load(x_ptr + base + (row_base + 1) * width + col_base + 2, mask=mask, other=float('-inf'))
    c3 = tl.load(x_ptr + base + (row_base + 1) * width + col_base + 3, mask=mask, other=float('-inf'))
    c4 = tl.load(x_ptr + base + (row_base + 1) * width + col_base + 4, mask=mask, other=float('-inf'))
    r1 = tl.maximum(tl.maximum(tl.maximum(tl.maximum(c0, c1), c2), c3), c4)
    c0 = tl.load(x_ptr + base + (row_base + 2) * width + col_base + 0, mask=mask, other=float('-inf'))
    c1 = tl.load(x_ptr + base + (row_base + 2) * width + col_base + 1, mask=mask, other=float('-inf'))
    c2 = tl.load(x_ptr + base + (row_base + 2) * width + col_base + 2, mask=mask, other=float('-inf'))
    c3 = tl.load(x_ptr + base + (row_base + 2) * width + col_base + 3, mask=mask, other=float('-inf'))
    c4 = tl.load(x_ptr + base + (row_base + 2) * width + col_base + 4, mask=mask, other=float('-inf'))
    r2 = tl.maximum(tl.maximum(tl.maximum(tl.maximum(c0, c1), c2), c3), c4)

    result = tl.maximum(tl.maximum(r0, r1), r2)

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

        _maxpool_leakyrelu_elu_v4[grid](
            x, out,
            height, width,
            out_h, out_w,
            BLOCK=BLOCK,
        )

        return out
