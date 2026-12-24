import torch
import triton
import triton.language as tl


@triton.jit
def _triu_neg_kernel(X, Y, M, N, DIAG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // N
    col = offs % N
    mask = offs < (M * N)
    keep = (col - row) >= DIAG
    x = tl.load(X + offs, mask=mask)
    y = tl.where(keep, -x, 0.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _triu_neg_kernel[grid](x, y, M, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return y
