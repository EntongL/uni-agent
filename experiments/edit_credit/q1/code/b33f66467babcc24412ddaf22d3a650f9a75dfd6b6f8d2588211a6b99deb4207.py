import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, batch_size, height, width,
                 shift0, shift1,
                 BLOCK: tl.constexpr):
    # each program handles one (b, h) row of width elements
    prog = tl.program_id(0)
    h = prog % height
    b = prog // height
    # source row: roll dims (0,1) by (shift0, shift1)
    # out[b, h, w] = x[(b - shift0) % batch, (h - shift1) % height, w]
    src_b = (b - shift0) % batch_size
    src_h = (h - shift1) % height
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    vals = tl.load(x_ptr + (src_b * height + src_h) * width + cols,
                   mask=mask, other=0.0)
    tl.store(out_ptr + (b * height + h) * width + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, height, width = x.shape
        shift0, shift1 = self.shift
        BLOCK = 256
        grid = (batch_size * height,)
        _roll_kernel.grid(grid)(
            x, out, batch_size, height, width,
            shift0, shift1,
            BLOCK=BLOCK,
        )
        return out
