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
    batch = tl.program_id(0)
    ch = tl.program_id(1)
    # output row for this (batch, channel): length = width + 2*pad
    out_row = out_ptr + (batch * channels + ch) * (width + 2 * pad)
    in_row = x_ptr + (batch * channels + ch) * width

    # left pad: replicate first element
    first = tl.load(in_row + 0)
    left_off = tl.arange(0, BLOCK_W)
    tl.store(out_row + left_off, tl.full((BLOCK_W,), first, dtype=x_ptr.dtype.element_ty),
             mask=left_off < pad)

    # middle: copy
    offs = tl.arange(0, BLOCK_W)
    mask = offs < width
    vals = tl.load(in_row + offs, mask=mask, other=0)
    tl.store(out_row + pad + offs, vals, mask=mask)

    # right pad: replicate last element
    last = tl.load(in_row + (width - 1))
    right_off = tl.arange(0, BLOCK_W)
    tl.store(out_row + pad + width + right_off,
             tl.full((BLOCK_W,), last, dtype=x_ptr.dtype.element_ty),
             mask=right_off < pad)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, width = x.shape
        pad = self.padding_size
        out = torch.empty((batch, channels, width + 2 * pad), device=x.device, dtype=x.dtype)
        BLOCK_W = max(triton.next_power_of_2(width), 16)
        _replication_pad1d_kernel[(batch, channels)](
            x, out, channels, width, pad, BLOCK_W=BLOCK_W,
        )
        return out
