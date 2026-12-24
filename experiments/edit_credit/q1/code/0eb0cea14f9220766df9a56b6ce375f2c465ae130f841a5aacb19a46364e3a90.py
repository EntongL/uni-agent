import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mesh_silu_kernel(X, Y, OUT, XN, YN, BLOCK_SIZE: tl.constexpr):
    # out[i, j] = silu(x[i]) + silu(y[j]); x broadcasts along j, y along i.
    # 1D idx -> i = idx // YN (x-index), j = idx % YN (y-index).
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = idx // YN
    j = idx % YN
    xi = tl.load(X + i)
    yj = tl.load(Y + j)
    out = xi * tl.sigmoid(xi) + yj * tl.sigmoid(yj)
    tl.store(OUT + idx, out)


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
        total = XN * YN
        _mesh_silu_kernel[(triton.cdiv(total, BLOCK),)](x, y, out, XN, YN, BLOCK_SIZE=BLOCK)
        return out
