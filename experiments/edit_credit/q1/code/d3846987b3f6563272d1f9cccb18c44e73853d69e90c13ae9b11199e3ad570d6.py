import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    X,                      # pointer to input tensor (contiguous, flat base)
    OUT,                    # pointer to output tensor (batch, dim1)
    flat_size,              # number of flattened columns per row
    dim1,
    dim2,
    BLOCK_SIZE: tl.constexpr,   # power-of-two >= dim2
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    base = row.to(tl.int64) * flat_size

    # The kernel reads exactly the two contiguous, non-overlapping slices that
    # make up the first dim2 flattened columns of this row:
    #   left  = x[:, :dim1]         (dim1 values)
    #   right = x[:, dim1:dim2]     (dim2-dim1 values)
    # Reconstruct the ordered full slice [left | right] (length dim2) in a
    # single vector, then reduce it to its maximum via tl.sort (the max is the
    # last, ascending-sorted element).  This avoids tl.max (two-operand form
    # lowers to a reduce that fails to compile here) and tl.logical_or /
    # tl.invert (absent from this build).
    lo_mask = offs < dim1
    hi_mask = (offs >= dim1) & (offs < dim2)
    lo = tl.load(X + base + offs, mask=lo_mask, other=0.0)
    hi = tl.load(X + base + dim1 + offs, mask=hi_mask, other=0.0)
    full = tl.where(lo_mask, lo, hi)          # ordered [left | right], length dim2

    s = tl.sort(full)                         # ascending
    idx_max = BLOCK_SIZE - 1
    m = tl.max(tl.where(tl.arange(0, BLOCK_SIZE) == idx_max, s, float("-inf")))
    res = (m != 0.0).to(tl.float32)           # logical_or(a,b) == max(a,b) != 0

    out_mask = offs < dim1
    tl.store(OUT + row.to(tl.int64) * dim1 + offs, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        flat = x.view(batch, -1)
        flat_size = flat.shape[1]
        dim1 = self.input_dim1
        dim2 = self.input_dim2
        out = torch.empty((batch, dim1), dtype=flat.dtype, device=flat.device)
        grid = (batch,)
        _flatten_logical_or_kernel[grid](
            flat, out, flat_size, dim1, dim2,
            BLOCK_SIZE=triton.next_power_of_2(dim2),
        )
        return out
