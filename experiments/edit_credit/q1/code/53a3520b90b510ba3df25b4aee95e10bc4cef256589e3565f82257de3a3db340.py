import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mesh_silu_kernel(X, Y, OUT, XN, YN, BLOCK_SIZE: tl.constexpr):
    # out[i, j] = silu(y[i]) + silu(x[j])   (torch.meshgrid([x, y]) row-major)
    # out dim 0 = y (size_y), out dim 1 = x (size_x).  Vectorized along dim 1.
    base = tl.program_id(0)
    i = base // XN            # y-index  -> row
    joffs = base + tl.arange(0, BLOCK_SIZE)   # x-index -> col, contiguous
    mask = joffs < XN
    yv = tl.load(Y + i)                 # scalar (one y value)
    xv = tl.load(X + joffs, mask=mask)  # vector (one row of x)
    out = yv * tl.sigmoid(yv) + xv * tl.sigmoid(xv)
    tl.store(OUT + i * XN + joffs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        XN = x.numel()   # size_x, contiguous dim 1
        YN = y.numel()   # size_y, dim 0
        out = torch.empty((YN, XN), dtype=x.dtype, device=x.device)

        BLOCK = 256
        _mesh_silu_kernel[(YN * XN // BLOCK,)](x, y, out, XN, YN, BLOCK_SIZE=BLOCK)
        return out
