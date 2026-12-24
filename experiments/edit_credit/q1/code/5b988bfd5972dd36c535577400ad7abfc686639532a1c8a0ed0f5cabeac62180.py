import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, diagonal,
                           M, N,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // N
    col = offs % N
    mask = offs < (M * N)
    keep = (col >= row + diagonal)
    x = tl.load(X + offs, mask=mask, other=0.0)
    # torch.triu: zero out entries below the diagonal
    x = tl.where(keep, x, 0.0)
    # torch.remainder(x, 3) = x - 3*floor(x/3); masked entries are exactly 0.0
    xr = x - 3.0 * tl.floor(x / 3.0)
    tl.store(Y + offs, xr, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        total = M * N
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _triu_remainder_kernel[grid](x, y, self.diagonal, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
