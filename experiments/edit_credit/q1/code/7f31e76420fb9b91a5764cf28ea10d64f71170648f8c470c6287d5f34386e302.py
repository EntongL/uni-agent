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
    # out shape: (batch, channels, width + 2*pad)
    out_width = width + 2 * pad
    # each program handles one (batch, channel) row of the output
    n_rows = batch * channels
    row = tl.program_id(0)
    if row >= n_rows:
        return
    b = row // channels
    c = row % channels
    # source row pointer: x[b, c, :]
    src_row = x_ptr + (b * channels + c) * width
    # destination row pointer: out[b, c, :]
    dst_row = out_ptr + (b * channels + c) * out_width

    # For each output column j in [0, out_width):
    #   source index = clamp(j - pad, 0, width - 1)
    # Process in blocks along the output width.
    for j0 in range(0, out_width, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        mask = j < out_width
        src_idx = tl.maximum(tl.minimum(j - pad, width - 1), 0)
        vals = tl.load(src_row + src_idx, mask=mask)
        tl.store(dst_row + j, vals, mask=mask)


def _replication_pad1d(x, pad):
    batch, channels, width = x.shape
    out = torch.empty((batch, channels, width + 2 * pad), dtype=x.dtype, device=x.device)
    n_rows = batch * channels
    grid = (n_rows,)
    BLOCK = 256
    _replication_pad1d_kernel[grid](
        x, out, batch, channels, width, pad,
        BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        return _replication_pad1d(x, self.padding_size)
