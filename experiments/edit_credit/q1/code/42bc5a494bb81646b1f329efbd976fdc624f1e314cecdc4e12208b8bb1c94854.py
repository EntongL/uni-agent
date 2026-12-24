import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(
    X_ptr, Y_ptr, OUT_ptr,
    sx, sy,
    BLOCK_SX: tl.constexpr, BLOCK_SY: tl.constexpr,
):
    # out[i, j] = silu(x[i]) + silu(y[j])
    # = row term (depends on i, broadcast over j) + col term (depends on j, broadcast over i)
    offs_i = tl.arange(0, BLOCK_SX)
    offs_j = tl.arange(0, BLOCK_SY)

    xi = tl.load(X_ptr + offs_i, mask=offs_i < sx, other=0.0)
    yj = tl.load(Y_ptr + offs_j, mask=offs_j < sy, other=0.0)

    term_i = _silu(xi)[:, None]
    term_j = _silu(yj)[None, :]
    out = term_i + term_j

    mask = (offs_i[:, None] < sx) & (offs_j[None, :] < sy)
    tl.store(OUT_ptr + offs_i[:, None] * sy + offs_j[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        sx = x.shape[0]
        sy = y.shape[0]
        out = torch.empty((sx, sy), device=x.device, dtype=x.dtype)

        BLOCK_SX = triton.next_power_of_2(max(1, sx))
        BLOCK_SY = triton.next_power_of_2(max(1, sy))

        _meshgrid_silu_kernel[(1,)](
            x, y, out, sx, sy,
            BLOCK_SX=BLOCK_SX, BLOCK_SY=BLOCK_SY,
        )
        return out
