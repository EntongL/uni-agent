import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr, width, out_width, pad,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) row.
    pid = tl.program_id(0)
    # x layout: [batch, channels, width]
    # out layout: [batch, channels, width + 2*pad]
    # We flatten (batch, channel) into a single index.
    # Total rows = batch * channels
    row = pid
    # Source row pointer
    src = x_ptr + row * width
    # Output row pointer
    dst = out_ptr + row * out_width

    # For each output column j in [0, out_width):
    #   src_col = clamp(j - pad, 0, width - 1)
    # We process in blocks of BLOCK columns.
    for j0 in range(0, out_width, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        j_mask = j < out_width
        src_col = tl.minimum(tl.maximum(j - pad, 0), width - 1)
        vals = tl.load(src + src_col, mask=j_mask, other=0)
        tl.store(dst + j, vals, mask=j_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        pad = self.padding_size
        out_width = width + 2 * pad
        out = torch.empty((batch, channels, out_width), dtype=x.dtype, device=x.device)
        total_rows = batch * channels
        grid = (total_rows,)
        _replication_pad1d_kernel[grid](
            x, out, width, out_width, pad,
            BLOCK=256,
        )
        return out
