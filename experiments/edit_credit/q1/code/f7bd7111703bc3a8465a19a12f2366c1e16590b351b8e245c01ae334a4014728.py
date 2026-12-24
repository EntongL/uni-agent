import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    X, Y,
    batch_size, channels, width, pad,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    c = row % channels
    b = row // channels

    src_row = X + (b * channels + c) * width
    dst_row = Y + (b * channels + c) * (width + 2 * pad)

    # middle: out[j] = in[j - pad] for j in [pad, width + pad)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < width
    vals = tl.load(src_row + (offs - pad), mask=mask)
    tl.store(dst_row + offs + pad, vals, mask=mask)

    # left replication: out[j] = in[0] for j in [0, pad)
    left_val = tl.load(src_row)
    lidx = tl.arange(0, BLOCK_SIZE)
    lm = lidx < pad
    tl.store(dst_row + lidx, left_val, mask=lm)

    # right replication: out[j] = in[width-1] for j in [width+pad, width+2*pad)
    right_val = tl.load(src_row + (width - 1))
    ridx = tl.arange(0, BLOCK_SIZE)
    rm = ridx < pad
    tl.store(dst_row + (width + pad) + ridx, right_val, mask=rm)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch_size, channels, width = x.shape
        pad = self.padding_size
        out_width = width + 2 * pad
        y = torch.empty((batch_size, channels, out_width), device=x.device, dtype=x.dtype)

        rows = batch_size * channels
        BLOCK_SIZE = triton.next_power_of_2(max(width, pad, 1))
        _replication_pad1d_kernel[(rows,)](
            x, y,
            batch_size, channels, width, pad,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
