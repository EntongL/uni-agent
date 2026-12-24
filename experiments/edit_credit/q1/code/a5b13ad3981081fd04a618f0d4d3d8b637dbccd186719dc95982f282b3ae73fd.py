import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, idx_ptr, out_ptr,
    in_channels, height, width,
    kernel_size, dilation, padding, num_cols,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (batch, channel) pair.
    pid_bc = tl.program_id(0)
    b = pid_bc // in_channels
    c = pid_bc % in_channels

    cols = tl.arange(0, BLOCK_C)
    col_mask = cols < num_cols
    safe_cols = tl.where(col_mask, cols, 0)

    # Gather index: which unfold output column to read for each output column.
    idx = tl.load(idx_ptr + b * num_cols + safe_cols, mask=col_mask, other=0)
    g_row = idx // width
    g_col = idx % width

    for kh in range(kernel_size):
        for kw in range(kernel_size):
            g_src_h = g_row * dilation + kh * dilation - padding
            g_src_w = g_col * dilation + kw * dilation - padding
            in_bounds = (g_src_h >= 0) & (g_src_h < height) & \
                        (g_src_w >= 0) & (g_src_w < width) & col_mask
            off = ((b * in_channels + c) * height + g_src_h) * width + g_src_w
            val = tl.load(x_ptr + off, mask=in_bounds, other=0.0)
            out_off = ((b * in_channels + c) * kernel_size * kernel_size +
                       kh * kernel_size + kw) * num_cols + safe_cols
            tl.store(out_ptr + out_off, val, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        batch_size, in_channels, height, width = x.shape
        num_cols = self.unfold_shape[2]
        out = torch.empty((batch_size, in_channels * self.kernel_size * self.kernel_size,
                           num_cols), device=x.device, dtype=x.dtype)
        block = 1
        while block < num_cols:
            block *= 2
        grid = (batch_size * in_channels,)
        _unfold_gather_kernel[grid](
            x, indices, out,
            in_channels, height, width,
            self.kernel_size, self.dilation, self.padding, num_cols,
            BLOCK_C=block,
        )
        return out
