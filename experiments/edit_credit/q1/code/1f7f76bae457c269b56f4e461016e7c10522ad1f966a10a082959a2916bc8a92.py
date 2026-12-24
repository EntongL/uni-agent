import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, M, N, DIAG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // N
    col = offs - row * N
    mask = offs < (M * N)
    x = tl.load(X + offs, mask=mask)
    in_tri = col >= (row + DIAG)
    absx = tl.abs(x)
    rem = tl.fmod(absx, 3.0)
    out = tl.where(in_tri, rem, 0.0)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _triu_remainder_kernel[grid](x, y, M, N, self.diagonal, BLOCK_SIZE)
        return y
