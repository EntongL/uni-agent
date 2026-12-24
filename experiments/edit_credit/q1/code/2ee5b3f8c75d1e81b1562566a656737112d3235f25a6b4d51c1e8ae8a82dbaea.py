import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr,
                           M, N,
                           k,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    col_mask = offs < N
    ptrs = x_ptr + row * N + offs
    x = tl.load(ptrs, mask=col_mask, other=0.0)
    keep = (offs - row) >= k
    x = tl.where(keep & col_mask, x, 0.0)
    # torch.remainder(x, 3): true Euclidean remainder (result always in [0,3)
    rem = (x % 3) % 3
    rem = (rem + 3) % 3
    tl.store(out_ptr + row * N + offs, rem, mask=col_mask)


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
