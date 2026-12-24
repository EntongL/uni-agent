import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    X, Y,
    width, out_width, pad,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = out_width

    row_start = pid * n_out
    row_end = tl.minimum(row_start + BLOCK_SIZE, n_out)

    offs = row_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < row_end

    # Map output position back to input position (clamped to valid range).
    src = offs - pad
    src = tl.maximum(src, 0)
    src = tl.minimum(src, width - 1)

    ptrs = X + pid * width + src
    val = tl.load(ptrs, mask=mask)

    optrs = Y + pid * n_out + offs
    tl.store(optrs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.pad = nn.ReplicationPad1d(padding_size)
        self.padding_size = padding_size

    def forward(self, x):
        x = x.contiguous()
        batch, channels, width = x.shape
        pad = self.padding_size
        out_width = width + 2 * pad

        y = torch.empty((batch, channels, out_width), dtype=x.dtype, device=x.device)

        # One program per (batch, channel) row.
        grid = (batch * channels,)
        _replication_pad1d_kernel[grid](
            x, y,
            width, out_width, pad,
            BLOCK_SIZE=1024,
        )
        return y
