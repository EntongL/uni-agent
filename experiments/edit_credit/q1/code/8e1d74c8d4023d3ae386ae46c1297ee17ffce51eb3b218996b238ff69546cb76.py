import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(x_ptr, out_ptr, channels, width, pad, BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    ch = tl.program_id(1)
    # output width = width + 2*pad
    out_w = width + 2 * pad
    # iterate over output columns in blocks
    for start in range(0, out_w, BLOCK_W):
        cols = start + tl.arange(0, BLOCK_W)
        mask = cols < out_w
        # source column: replicate left edge for cols < pad,
        # replicate right edge for cols >= pad + width
        src = cols - pad
        src = tl.maximum(src, 0)
        src = tl.minimum(src, width - 1)
        vals = tl.load(x_ptr + (batch * channels + ch) * width + src, mask=mask, other=0.0)
        tl.store(out_ptr + (batch * channels + ch) * out_w + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        pad = self.padding_size
        out_w = width + 2 * pad
        out = torch.empty((batch, channels, out_w), device=x.device, dtype=x.dtype)
        BLOCK_W = 128
        grid = (batch, channels)
        _replication_pad1d_kernel[grid](
            x, out, channels, width, pad, BLOCK_W=BLOCK_W,
        )
        return out
