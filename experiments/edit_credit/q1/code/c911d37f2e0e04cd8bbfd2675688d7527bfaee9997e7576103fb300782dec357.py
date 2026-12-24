import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    batch, channels, width, pad,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) row
    b = pid // channels
    c = pid % channels

    row_in = x_ptr + (b * channels + c) * width
    row_out = out_ptr + (b * channels + c) * (width + 2 * pad)

    # left pad: replicate first element
    first = tl.load(row_in + 0)
    for i in range(0, pad):
        tl.store(row_out + i, first)

    # middle: copy
    for start in range(0, width, BLOCK_W):
        offs = start + tl.arange(0, BLOCK_W)
        mask = offs < width
        vals = tl.load(row_in + offs, mask=mask, other=0.0)
        tl.store(row_out + pad + offs, vals, mask=mask)

    # right pad: replicate last element
    last = tl.load(row_in + (width - 1))
    for i in range(0, pad):
        tl.store(row_out + pad + width + i, last)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        pad = self.padding_size
        out = torch.empty((batch, channels, width + 2 * pad),
                          dtype=x.dtype, device=x.device)
        grid = (batch * channels,)
        _replication_pad1d_kernel[grid](
            x, out, batch, channels, width, pad,
            BLOCK_W=256,
        )
        return out
