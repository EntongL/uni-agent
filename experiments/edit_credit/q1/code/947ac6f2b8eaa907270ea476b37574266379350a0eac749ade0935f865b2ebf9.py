import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(
    X, Y, OUT,
    sx, sy,
    BLOCK_SJ: tl.constexpr,
):
    row = tl.program_id(0)
    xrow = _silu(tl.load(X + row))
    base = OUT + row * sy
    for j0 in range(0, sy, BLOCK_SJ):
        offs = j0 + tl.arange(0, BLOCK_SJ)
        mask = offs < sy
        yv = tl.load(Y + offs, mask=mask)
        out = xrow + _silu(yv)
        tl.store(base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        sx = x.shape[0]
        sy = y.shape[0]
        out = torch.empty((sx, sy), device=x.device, dtype=x.dtype)
        BLOCK_SJ = 128
        grid = (sx,)
        _meshgrid_silu_kernel[grid](x, y, out, sx, sy, BLOCK_SJ=BLOCK_SJ)
        return out
