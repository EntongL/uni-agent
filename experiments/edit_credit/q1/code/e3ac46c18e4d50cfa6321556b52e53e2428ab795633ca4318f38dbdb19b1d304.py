import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr, out_ptr,
    width, pad,
    BLOCK: tl.constexpr,
):
    # One program per output row. Output row = [left-pad | interior | right-pad].
    # Interior copied verbatim; edges replicate the nearest interior element.
    row = tl.program_id(0)
    x_row = x_ptr + row * width
    out_row = out_ptr + row * (width + 2 * pad)
    o = tl.arange(0, BLOCK)
    # left edge: replicate x[row, 0]
    tl.store(out_row + o, tl.load(x_row + 0), mask=o < pad)
    # interior: copy
    tl.store(out_row + o, tl.load(x_row + (o - pad)),
             mask=(o >= pad) & (o < pad + width))
    # right edge: replicate x[row, width-1]
    tl.store(out_row + o, tl.load(x_row + (width - 1)), mask=o >= pad + width)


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
        b, c, w = x.shape
        pad = self.padding_size
        out = torch.empty((b, c, w + 2 * pad), dtype=x.dtype, device=x.device)
        grid = (b * c,)
        _replication_pad1d_kernel[grid](
            x, out, w, pad, BLOCK=max(_next_pow2(w + 2 * pad), 16),
        )
        return out
