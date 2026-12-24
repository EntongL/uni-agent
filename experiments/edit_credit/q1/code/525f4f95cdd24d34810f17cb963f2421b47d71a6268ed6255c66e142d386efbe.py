import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Y, N, DIAGONAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0)
    # logical_not on a bool tensor
    val = (x == 0)
    # tril mask: keep element if (col - row) <= DIAGONAL
    row = offs // N
    col = offs % N
    keep = (col - row) <= DIAGONAL
    val = tl.where(keep, val, False)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _logical_not_tril_kernel[grid](x, y, N, self.input_dim, BLOCK_SIZE=BLOCK_SIZE)
        return y
