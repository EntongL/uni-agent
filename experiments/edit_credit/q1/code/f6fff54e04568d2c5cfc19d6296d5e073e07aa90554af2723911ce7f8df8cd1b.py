import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    shift, kH, kW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    # output rows: output index i corresponds to top-left (i // kW, i % kW)
    out_rows = (H - kH + 1) * (W - kW + 1)
    for i0 in range(0, out_rows, BLOCK_H):
        i = i0 + tl.arange(0, BLOCK_H)
        i_mask = i < out_rows
        row = i // kW
        col = i % kW
        # gather positions in rolled image
        src_row = (row + tl.arange(0, kH) + shift) % H
        src_col = (col + tl.arange(0, kW) + shift) % W
        # load kH x kW patch: shape [BLOCK_H, kH, kW]
        # x layout: [N, C, H, W]
        base = (n * C + c) * H * W
        patch = tl.load(
            x_ptr + base + src_row[:, None, None] * W + src_col[None, :, None],
            mask=i_mask[:, None, None],
            other=0.0,
        )
        # unfold: for each output position, flatten patch in row-major (kH, kW)
        # F.unfold output shape: [N, C*kH*kW, L] where L = (H-kH+1)*(W-kW+1)
        # output[n, c*kH*kW + kH*ky + kx, i] = patch[i, ky, kx]
        # We store to out_ptr at [n, c, i, ky, kx] -> index:
        # out index = ((n * C + c) * out_rows + i) * kH * kW + ky * kW + kx
        out_idx = ((n * C + c) * out_rows + i) * kH * kW
        tl.store(
            out_ptr + out_idx[:, None, None]
            + tl.arange(0, kH)[None, :, None] * kW
            + tl.arange(0, kW)[None, None, :],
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
            self.shift_amount, kH, kW,
            BLOCK_H=BLOCK_H,
            BLOCK_W=W,
        )
        return out
