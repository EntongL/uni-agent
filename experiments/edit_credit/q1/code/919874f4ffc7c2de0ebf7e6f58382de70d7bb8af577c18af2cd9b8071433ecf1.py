import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    batch_size, channels, width, pad,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    # output width = width + 2*pad
    out_width = width + 2 * pad
    col_start = tl.program_id(2) * BLOCK_W
    if col_start >= out_width:
        return
    cols = col_start + tl.arange(0, BLOCK_W)
    col_mask = cols < out_width
    # map output column to input column, clamped to [0, width-1]
    src_col = cols - pad
    src_col = tl.maximum(tl.minimum(src_col, width - 1), 0)
    vals = tl.load(x_ptr + (b * channels + c) * width + src_col,
                   mask=col_mask, other=0.0)
    tl.store(out_ptr + (b * channels + c) * out_width + cols, vals,
             mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch_size, channels, width = x.shape
        pad = self.padding_size
        out_width = width + 2 * pad
        out = torch.empty((batch_size, channels, out_width),
                          device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (batch_size, channels, (out_width + BLOCK_W - 1) // BLOCK_W)
        _replication_pad1d_kernel[grid](
            x, out, batch_size, channels, width, pad,
            BLOCK_W=BLOCK_W,
        )
        return out
