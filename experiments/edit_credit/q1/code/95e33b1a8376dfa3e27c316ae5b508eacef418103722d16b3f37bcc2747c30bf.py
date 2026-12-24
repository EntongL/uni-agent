import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(x_ptr, out_ptr,
                               width, out_width, pad,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    off = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < out_width

    # left-pad replication: out[..., c] = x[..., clamp(c - pad, 0, width-1)]
    src = off - pad
    src = tl.minimum(tl.maximum(src, 0), width - 1)
    val = tl.load(x_ptr + row * width + src, mask=mask)
    tl.store(out_ptr + row * out_width + off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        p = self.padding_size
        out_width = width + 2 * p
        out = torch.empty((batch, channels, out_width), device=x.device, dtype=x.dtype)
        rows = batch * channels
        BLOCK_SIZE = 256
        grid = (rows, triton.cdiv(out_width, BLOCK_SIZE))
        _replication_pad1d_kernel[grid](x, out, width, out_width, p, BLOCK_SIZE=BLOCK_SIZE)
        return out
