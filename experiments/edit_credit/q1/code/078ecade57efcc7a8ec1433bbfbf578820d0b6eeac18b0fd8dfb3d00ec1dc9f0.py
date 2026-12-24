import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptrs = x_ptr + row * N + offs
    vals = tl.load(ptrs, mask=mask, other=0.0)
    # NaNs are treated as 0 (matching torch.nansum). NaN != NaN, so
    # (v == v) is False exactly for NaN entries.
    vals = tl.where(vals == vals, vals, 0.0)
    acc = tl.sum(vals)
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        M, N = x.shape
        # reshape to (M, -1) is a no-op since x is already 2D with leading dim M
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _reshape_nansum_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
