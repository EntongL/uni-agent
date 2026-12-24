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
    b = tl.program_id(0)
    c = tl.program_id(1)

    out_width = width + 2 * pad
    row_in = x_ptr + (b * channels + c) * width
    row_out = out_ptr + (b * channels + c) * out_width

    for start in range(0, out_width, BLOCK_W):
        idx = start + tl.arange(0, BLOCK_W)
        mask = idx < out_width
        src = idx - pad
        src_clamped = tl.minimum(tl.maximum(src, 0), width - 1)
        val = tl.load(row_in + src_clamped, mask=mask, other=0.0)
        tl.store(row_out + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, width = x.shape
        pad = self.padding_size
        out_width = width + 2 * pad
        out = torch.empty((batch_size, channels, out_width), device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (batch_size, channels)
        _replication_pad1d_kernel[grid](
            x, out, channels, width, pad,
            BLOCK_W=BLOCK_W,
        )
        return out
