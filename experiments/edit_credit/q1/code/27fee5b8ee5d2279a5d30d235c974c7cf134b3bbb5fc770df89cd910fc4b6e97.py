import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_meshgrid_kernel(x_ptr, y_ptr, out_ptr, X, Y, X_BLOCK, Y_BLOCK):
    pid = tl.program_id(0)
    x_idx = tl.arange(0, X_BLOCK)
    y_idx = tl.arange(0, Y_BLOCK)
    xv = tl.load(x_ptr + x_idx)
    yv = tl.load(y_ptr + y_idx)
    sx = xv * tl.sigmoid(xv)
    sy = yv * tl.sigmoid(yv)
    out = sx[:, None] + sy[None, :]
    off = (x_idx[:, None] * Y + y_idx[None, :])
    tl.store(out_ptr + off, out)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        X = x.numel()
        Y = y.numel()
        out = torch.empty((X, Y), device=x.device, dtype=x.dtype)
        x = x.contiguous()
        y = y.contiguous()
        X_BLOCK = triton.next_power_of_2(X)
        Y_BLOCK = triton.next_power_of_2(Y)
        _silu_meshgrid_kernel[(1,)](x, y, out, X, Y, X_BLOCK, Y_BLOCK)
        return out
