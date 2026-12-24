import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X_ptr, OUT_ptr,
                    N,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    # first tile establishes element dtype and seeds the accumulator vector
    first_mask = offs < N
    acc_vec = tl.load(base + offs, mask=first_mask)
    for start in tl.range(BLOCK_SIZE, N, BLOCK_SIZE):
        cols = start + offs
        mask = cols < N
        vals = tl.load(base + cols, mask=mask)
        acc_vec += vals
    res = tl.sum(acc_vec, axis=0)
    tl.store(OUT_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = x2.size(0)
        N = x2.size(1)
        out = torch.empty((M,), device=x2.device, dtype=x2.dtype)
        # single tile wide enough to cover N when N is a power of two;
        # otherwise a bounded tile with a tl.range reduction loop.
        FULL_TILE = 1024
        if triton.next_power_of_2(N) <= FULL_TILE:
            BLOCK_SIZE = triton.next_power_of_2(N)
        else:
            BLOCK_SIZE = FULL_TILE
        _row_sum_kernel[(M,)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
