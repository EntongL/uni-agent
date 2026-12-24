import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, h, w, n):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # linspace(-1, 1, n) value at index i: -1 + 2*i/(n-1)
    gx = -1.0 + 2.0 * (col + 1.0) / (w - 1.0)
    gy = -1.0 + 2.0 * (row + 1.0) / (h - 1.0)
    scale = gx * gy
    off = ((row * w) + col) * n
    vals = tl.load(x_ptr + off + tl.arange(0, 32))
    tl.store(out_ptr + off + tl.arange(0, 32), vals * scale)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        out = torch.empty_like(x)
        h, w = self.grid_shape
        _scale_kernel[(h, w)](x, out, h, w, x.shape[2])
        return out
