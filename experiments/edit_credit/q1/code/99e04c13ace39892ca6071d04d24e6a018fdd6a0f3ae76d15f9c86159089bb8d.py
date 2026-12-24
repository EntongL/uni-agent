import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, N, diagonal, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    inb = offs < N
    col = row - diagonal
    keep = inb & (offs >= col)
    x = tl.load(x_ptr + row * N + offs, mask=keep)
    r = x - 3.0 * tl.floor(x / 3.0)
    tl.store(out_ptr + row * N + offs, r, mask=keep)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 16))
        _triu_remainder_kernel[(M,)](x, out, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return out
