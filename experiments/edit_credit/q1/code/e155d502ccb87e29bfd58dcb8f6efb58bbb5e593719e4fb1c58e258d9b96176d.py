import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, N, diagonal, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.arange(0, BLOCK_SIZE)
    mask = col_off < N
    vals = tl.load(x_ptr + row * N + col_off, mask=mask)
    keep = (col_off >= row + diagonal) & mask
    vals = tl.where(keep, vals, 0.0)
    res = vals - tl.floor(vals / 3) * 3
    tl.store(out_ptr + row * N + col_off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        M = x.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _triu_remainder_kernel[(M,)](x, out, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return out
