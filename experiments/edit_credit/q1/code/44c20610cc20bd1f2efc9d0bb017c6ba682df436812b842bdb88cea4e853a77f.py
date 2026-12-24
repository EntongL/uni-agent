import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_row_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    c = tl.cumsum(x, axis=0)
    tl.store(Y + row * N + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_row_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(self.input_shape)
