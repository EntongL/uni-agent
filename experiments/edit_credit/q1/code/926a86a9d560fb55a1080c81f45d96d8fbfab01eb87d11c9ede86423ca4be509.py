import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mesh_silu_kernel(X, Y, OUT, XN, YN, BLOCK_SIZE: tl.constexpr):
    # out[i, j] = silu(x[i]) + silu(y[j]); x broadcasts along j, y along i.
    # Vectorized along the contiguous j (column) axis for coalesced access:
    # a program handles j in [base, base+BLOCK); i = base // YN (single row).
    base = tl.program_id(0)
    i = base // YN
    joffs = base + tl.arange(0, BLOCK_SIZE)
    mask = joffs < YN
    xi = tl.load(X + i)                      # scalar
    yj = tl.load(Y + joffs, mask=mask)       # vector (broadcast y row)
    sx = xi * tl.sigmoid(xi)                 # scalar
    sy = yj * tl.sigmoid(yj)                 # vector
    tl.store(OUT + i * YN + joffs, sx + sy, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        XN = x.numel()
        YN = y.numel()
        out = torch.empty((XN, YN), dtype=x.dtype, device=x.device)

        BLOCK = 256
        _mesh_silu_kernel[(XN * YN // BLOCK,)](x, y, out, XN, YN, BLOCK_SIZE=BLOCK)
        return out
