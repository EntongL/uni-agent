import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    channels, width, pad,
    BLOCK_W: tl.constexpr,
):
    batch = tl.program_id(0)
    channel = tl.program_id(1)

    # output width = width + 2*pad
    # for output index j in [0, width + 2*pad):
    #   src index = min(max(j - pad, 0), width - 1)
    # x layout: [batch, channels, width], stride channels*width, width, 1
    row_in = x_ptr + (batch * channels + channel) * width
    row_out = out_ptr + (batch * channels + channel) * (width + 2 * pad)

    out_w = width + 2 * pad
    for start in range(0, out_w, BLOCK_W):
        cols = start + tl.arange(0, BLOCK_W)
        mask = cols < out_w
        src = tl.minimum(tl.maximum(cols - pad, 0), width - 1)
        vals = tl.load(row_in + src, mask=mask)
        tl.store(row_out + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        out_w = width + 2 * self.padding_size
        out = torch.empty((batch, channels, out_w), dtype=x.dtype, device=x.device)
        BLOCK_W = 128
        grid = (batch, channels)
        _replication_pad1d_kernel[grid](
            x, out, channels, width, self.padding_size,
            BLOCK_W=BLOCK_W,
        )
        return out
