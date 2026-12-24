import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_dim1_kernel(X, OUT,
                        N,
                        BLOCK_SIZE: tl.constexpr):
    # One program per row. X is the contiguous reshape view of shape (M, N).
    # nansum over dim=1 == per-row sum with NaN entries replaced by 0.
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(base + offs, mask=mask, other=0.0)
    is_nan = val != val
    val = tl.where(is_nan, val * 0.0, val)
    acc = tl.sum(val, axis=0)
    tl.store(OUT + row, acc)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        # The reference does: reshape to self.new_shape (a pure view, no copy),
        # then nansum over dim=1. Compute that per-row NaN-aware sum in Triton.
        xr = x.reshape(self.new_shape)          # view, same contiguous data
        M, N = xr.shape[0], xr.shape[1]
        out = torch.empty((M,), dtype=xr.dtype, device=xr.device)

        if N > 0:
            block = triton.next_power_of_2(N)
            _nansum_dim1_kernel[(M,)](xr, out, N, BLOCK_SIZE=block)

        return out
