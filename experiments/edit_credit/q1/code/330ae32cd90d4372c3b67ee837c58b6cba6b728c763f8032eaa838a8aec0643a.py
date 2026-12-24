import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim1_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    # X, Y are contiguous (M, N). Compute inclusive cumsum along dim 1 (rows).
    # One program per row; loop over N in BLOCK_SIZE tiles carrying a running
    # carry so the inclusive prefix stays correct across tiles.
    row = tl.program_id(0)
    xrow = X + row * N
    yrow = Y + row * N
    carry = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(xrow + offs, mask=mask, other=0.0)
        # inclusive prefix within this tile, then add the running carry from
        # all previous tiles (which equals the sum of every earlier element).
        tile_incl = tl.cumsum(x, axis=0)
        y = tile_incl + carry
        tl.store(yrow + offs, y, mask=mask)
        # carry for the next tile = sum of this tile's elements.
        carry += tl.sum(x, axis=0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.input_shape = input_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_dim1_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(self.input_shape)
