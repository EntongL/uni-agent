import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    batch_size, channels, width, pad,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) row.
    row = tl.program_id(0)
    b = row // channels
    c = row % channels

    x_row = x_ptr + (b * channels + c) * width
    out_row = out_ptr + (b * channels + c) * (width + 2 * pad)

    # Left padding: replicate first element
    first = tl.load(x_row + 0)
    left_off = tl.arange(0, BLOCK)
    tl.store(out_row + left_off, tl.full((BLOCK,), first, dtype=x_ptr.dtype.element_ty),
             mask=left_off < pad)

    # Middle: copy original
    mid_off = tl.arange(0, BLOCK)
    tl.store(out_row + pad + mid_off, tl.load(x_row + mid_off),
             mask=mid_off < width)

    # Right padding: replicate last element
    last = tl.load(x_row + (width - 1))
    right_off = tl.arange(0, BLOCK)
    tl.store(out_row + pad + width + right_off,
             tl.full((BLOCK,), last, dtype=x_ptr.dtype.element_ty),
             mask=right_off < pad)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch_size, channels, width = x.shape
        pad = self.padding_size
        out = torch.empty((batch_size, channels, width + 2 * pad),
                          dtype=x.dtype, device=x.device)
        block = max(_next_pow2(max(width, pad)), 16)
        grid = (batch_size * channels,)
        _replication_pad1d_kernel[grid](
            x, out, batch_size, channels, width, pad,
            BLOCK=block,
        )
        return out
