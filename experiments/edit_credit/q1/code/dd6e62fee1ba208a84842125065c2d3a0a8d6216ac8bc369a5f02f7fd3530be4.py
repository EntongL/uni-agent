import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    shift,
    kH: tl.constexpr,
    kW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    out_w = W - kW + 1
    out_h = H - kH + 1
    out_rows = out_h * out_w
    total_channels = C * kH * kW
    for i0 in range(0, out_rows, BLOCK_H):
        i = i0 + tl.arange(0, BLOCK_H)
        i_mask = i < out_rows
        row = i // out_w
        col = i % out_w
        src_row = (row[:, None] + tl.arange(0, kH)[None, :] - shift) % H
        src_col = (col[:, None] + tl.arange(0, kW)[None, :] - shift) % W
        base = (n * C + c) * H * W
        # patch shape: [BLOCK_H, kH, kW]
        patch = tl.load(
            x_ptr + base + src_row[:, :, None] * W + src_col[:, None, :],
            mask=i_mask[:, None, None],
            other=0.0,
        )
        # out layout: [N, C*kH*kW, L] contiguous
        # out[n, c*kH*kW + ky*kW + kx, i]
        # offset = n * total_channels * out_rows + (c*kH*kW + ky*kW + kx) * out_rows + i
        # patch[b, ky, kx] -> offset = n*total_channels*out_rows + (c*kH*kW + ky*kW + kx)*out_rows + i[b]
        # index shape must be [BLOCK_H, kH, kW]
        # i[:, None, None] -> [BLOCK_H, 1, 1]
        # (ky*kW + kx) * out_rows with ky=[1,kH,1], kx=[1,1,kW] -> [1, kH, kW]
        out_offset = (
            n * total_channels * out_rows
            + c * kH * kW * out_rows
            + i[:, None, None]
            + (tl.arange(0, kH)[None, :, None] * kW
               + tl.arange(0, kW)[None, None, :]) * out_rows
        )
        tl.store(
            out_ptr + out_offset,
            patch,
            mask=i_mask[:, None, None],
        )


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
        kH, kW = self.kernel_size
        out_rows = (H - kH + 1) * (W - kW + 1)
        out = torch.empty((N, C * kH * kW, out_rows), dtype=x.dtype, device=x.device)
        BLOCK_H = 32
        grid = (N, C)
        _roll_unfold_kernel[grid](
            x, out,
            N, C, H, W,
            self.shift_amount,
            kH=kH,
            kW=kW,
            BLOCK_H=BLOCK_H,
        )
        return out
