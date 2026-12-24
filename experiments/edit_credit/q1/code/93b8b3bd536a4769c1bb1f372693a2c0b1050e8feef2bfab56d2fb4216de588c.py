import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    channels, width, pad, out_width,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) slice along the width dim.
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    x_base = x_ptr + (b * channels + c) * width
    out_base = out_ptr + (b * channels + c) * out_width

    # Output width layout: [pad replicated | original | pad replicated]
    # For output column j:
    #   j < pad            -> replicate x[0]
    #   pad <= j < pad+width -> x[j - pad]
    #   j >= pad+width     -> replicate x[width-1]

    # We iterate over output columns in blocks of BLOCK.
    for start in range(0, out_width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < out_width

        # Determine source index for each output column
        # left region: cols < pad -> src 0
        # middle: pad <= cols < pad+width -> cols - pad
        # right: cols >= pad+width -> width - 1
        src = tl.where(cols < pad, 0,
                       tl.where(cols < pad + width, cols - pad, width - 1))
        src = tl.minimum(tl.maximum(src, 0), width - 1)

        vals = tl.load(x_base + src, mask=mask, other=0)
        tl.store(out_base + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        out_width = x.shape[2] + 2 * self.padding_size
        out = torch.empty((x.shape[0], x.shape[1], out_width),
                          dtype=x.dtype, device=x.device)
        grid = (x.shape[0] * x.shape[1],)
        _replication_pad1d_kernel[grid](
            x, out,
            x.shape[1], x.shape[2], self.padding_size, out_width,
            BLOCK=256,
        )
        return out
