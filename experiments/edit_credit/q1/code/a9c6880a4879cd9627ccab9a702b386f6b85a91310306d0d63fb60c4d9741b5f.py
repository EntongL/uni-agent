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
    # truncating floor-mod by 3 (matches NPU remainder(x, 3) semantics)
    q = tl.floor(x / 3.0)
    rem = x - q * 3.0
    in_tri = col >= (row + DIAG)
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
