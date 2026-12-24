import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, M, N, DIAG):
    row = tl.program_id(0)
    col = tl.program_id(1)
    keep = col - row >= DIAG
    x = tl.load(X + row * N + col)
    r = x - 3.0 * tl.floor(x / 3.0)
    out = tl.where(keep, r, 0.0)
    tl.store(Y + row * N + col, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        y = torch.empty_like(x)
        M, N = x.shape
        _triu_remainder_kernel[(M, N)](x, y, M, N, self.diagonal)
        return y
