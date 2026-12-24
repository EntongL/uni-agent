import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(x_ptr, out_ptr,
                              x_stride_b, x_stride_c,
                              out_stride_b, out_stride_c,
                              width, out_width, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    x_base = x_ptr + b * x_stride_b + c * x_stride_c
    out_base = out_ptr + b * out_stride_b + c * out_stride_c

    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, out_width, BLOCK_SIZE):
        idx = start + offs
        # source index: replicate left pad (0) and right pad (width-1)
        src = tl.minimum(tl.maximum(idx, 0), width - 1)
        mask = idx < out_width
        vals = tl.load(x_base + src, mask=mask)
        tl.store(out_base + idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        p = self.padding_size
        out_width = width + 2 * p
        out = torch.empty((batch, channels, out_width), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (batch, channels)
        _replication_pad1d_kernel[grid](
            x, out,
            x.stride(0), x.stride(1),
            out.stride(0), out.stride(1),
            width, out_width, BLOCK_SIZE=BLOCK_SIZE)
        return out
