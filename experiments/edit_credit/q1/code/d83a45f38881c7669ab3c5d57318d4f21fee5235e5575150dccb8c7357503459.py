import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x, out,
                     batch_size, channels_half, height, width,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # row indexes over batch_size * height * width
    bw = width
    bh = height * width
    b = row // bh
    rem = row % bh
    h = rem // bw
    w = rem % bw

    base = x + (b * channels_half * 2 + 0) * height * width + h * width + w
    # We need max over c in [0, channels_half) of x[b, c, h, w] * sigmoid(x[b, c+channels_half, h, w])
    # stride between c and c+channels_half is channels_half * height * width
    c_stride = channels_half * height * width
    val = tl.full((), float("-inf"), dtype=x.dtype.element_ty)
    for c in range(0, channels_half):
        xa = tl.load(base + c * height * width)
        xb = tl.load(base + c_stride + c * height * width)
        y = xa * tl.sigmoid(xb)
        val = tl.maximum(val, y)
    tl.store(out + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        channels_half = channels // 2
        out = torch.empty((batch_size, height, width), device=x.device, dtype=x.dtype)
        row_count = batch_size * height * width
        _glu_amax_kernel[(row_count,)](x, out, batch_size, channels_half, height, width,
                                       BLOCK_SIZE=1)
        return out
