import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_meshgrid_kernel(
    X, Y, OUT,
    size_x, size_y,
    BLK_Y: tl.constexpr,
):
    """out[i, j] = silu(x[i]) + silu(y[j]).

    Each program owns one row i of the (size_x, size_y) output tile and loops
    over contiguous column tiles of width BLK_Y.
    """
    i = tl.program_id(0)

    xi = tl.load(X + i)
    silu_xi = xi * tl.sigmoid(xi)

    y0 = tl.arange(0, BLK_Y)
    y_base = Y + y0
    o_base = OUT + i * size_y + y0

    for c in range(0, size_y, BLK_Y):
        j = c + y0
        mask = j < size_y
        yj = tl.load(y_base + c, mask=mask)
        silu_yj = yj * tl.sigmoid(yj)
        tl.store(o_base + c, silu_xi + silu_yj, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), device=x.device, dtype=x.dtype)
        BLK_Y = 64
        _silu_meshgrid_kernel[(size_x,)](
            x, y, out,
            size_x, size_y,
            BLK_Y=BLK_Y,
        )
        return out
