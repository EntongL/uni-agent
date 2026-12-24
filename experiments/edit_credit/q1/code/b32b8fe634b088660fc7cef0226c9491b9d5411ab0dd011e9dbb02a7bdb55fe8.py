import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    batch, channels, width, pad,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) row.
    row = tl.program_id(0)
    if row >= batch * channels:
        return
    b = row // channels
    c = row % channels

    src_row_ptr = x_ptr + (b * channels + c) * width
    out_row_ptr = out_ptr + (b * channels + c) * (width + 2 * pad)

    # left pad: replicate first element
    first = tl.load(src_row_ptr + 0)
    left_idx = tl.arange(0, BLOCK)
    tl.store(out_row_ptr + left_idx, first, mask=left_idx < pad)

    # copy main body
    for i in range(0, width, BLOCK):
        col = i + tl.arange(0, BLOCK)
        mask = col < width
        vals = tl.load(src_row_ptr + col, mask=mask, other=0)
        tl.store(out_row_ptr + pad + col, vals, mask=mask)

    # right pad: replicate last element
    last = tl.load(src_row_ptr + (width - 1))
    right_idx = tl.arange(0, BLOCK)
    tl.store(out_row_ptr + pad + width + right_idx, last, mask=right_idx < pad)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        out = torch.empty((batch, channels, width + 2 * self.padding_size),
                          dtype=x.dtype, device=x.device)
        grid = (batch * channels,)
        _replication_pad1d_kernel[grid](
            x, out, batch, channels, width, self.padding_size,
            BLOCK=256,
        )
        return out
