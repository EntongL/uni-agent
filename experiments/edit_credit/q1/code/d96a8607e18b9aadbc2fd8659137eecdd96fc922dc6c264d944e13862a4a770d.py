import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kh, kw,
    shift,
    OUT_C,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    oy = tl.program_id(2)
    ox = tl.program_id(3)

    kh = kh
    kw = kw
    out_cols = H - kh + 1
    out_rows = W - kw + 1

    # output channel index for this (c, oy, ox)
    oc = c * out_cols * out_rows + oy * out_rows + ox

    # top-left of the 3x3 window in rolled space
    ry0 = oy
    rx0 = ox

    # gather the kh x kw window from rolled x
    # rolled index: src_y = (ry0 + j - shift) % H, src_x = (rx0 + i - shift) % W
    j = tl.arange(0, BLOCK_H)
    i = tl.arange(0, BLOCK_W)
    # mask for valid kernel window (kh x kw)
    mask = (j < kh) & (i < kw)

    src_y = (ry0 + j - shift) % H
    src_x = (rx0 + i - shift) % W

    # x layout: [N, C, H, W], contiguous
    # element at (n, c, src_y, src_x)
    addr = ((n * C + c) * H + src_y[:, None]) * W + src_x[None, :]
    vals = tl.load(x_ptr + addr, mask=mask, other=0.0)

    # unfold output layout: [N, C*kh*kw, out_rows*out_cols]
    # out[n, oc, p] where p = oy * out_rows + ox
    out_addr = n * OUT_C * (out_rows * out_cols) + oc * (out_rows * out_cols) + (oy * out_rows + ox)
    tl.store(out_ptr + out_addr, tl.sum(vals))


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        out_rows = W - kw + 1
        out_cols = H - kh + 1
        OUT_C = C * kh * kw
        out = torch.empty((N, OUT_C, out_rows * out_cols), device=x.device, dtype=x.dtype)

        grid = (N, C, out_cols, out_rows)
        _roll_unfold_kernel[grid](
            x, out,
            N, C, H, W,
            kh, kw,
            self.shift_amount,
            OUT_C,
            BLOCK_H=kh,
            BLOCK_W=kw,
            num_warps=1,
        )
        return out
