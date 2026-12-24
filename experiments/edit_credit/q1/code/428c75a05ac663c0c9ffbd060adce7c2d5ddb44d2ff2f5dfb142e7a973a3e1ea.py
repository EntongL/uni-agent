import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_col_kernel(x_ptr, out_ptr, R, C):
    """Cumulative product along dim 0 for a row-major tensor with R leading rows.

    Each program handles one column index col (a trailing multi-index flattened
    to a scalar). It walks down the R rows accumulating the product and stores
    each running product to the matching output slot. All quantities here are
    scalar (rank-0), so pointer + scalar-index load/store is well formed.
    """
    col = tl.program_id(0)
    one = tl.full((), 1.0, dtype=x_ptr.dtype.element_ty)
    acc = one
    for r in range(0, R):
        idx = r * C + col
        val = tl.load(x_ptr + idx)
        acc = acc * val
        tl.store(out_ptr + idx, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)

        ndim = x.dim()
        if ndim == 0:
            out.copy_(x)
            return out

        if ndim == 1:
            R = shape[0]
            C = 1
            _cumprod_col_kernel[(1,)](x, out, R, C)
            return out

        # ndim >= 2: cumprod along dim 0.
        # Collapse dims 1..ndim-1 into a single column index so that elements
        # sharing the same trailing multi-index but differing in dim0 are
        # exactly R-stride (C apart) in row-major linear memory.
        R = shape[0]
        C = 1
        for d in shape[1:]:
            C *= d
        _cumprod_col_kernel[(C,)](x, out, R, C)
        return out
