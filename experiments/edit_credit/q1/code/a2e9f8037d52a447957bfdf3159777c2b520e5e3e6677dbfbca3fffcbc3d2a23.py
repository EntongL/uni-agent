import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diagonal, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    col = row - diagonal
    mask = offs >= col
    x = tl.load(x_ptr + row * N + offs, mask=mask)
    r = x - 3.0 * tl.floor(x / 3.0)
    tl.store(out_ptr + row * N + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        _triu_remainder_kernel[(M,)](x, out, M, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return out
