import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_col_kernel(x_ptr, out_ptr, R, C):
    """Cumulative product along dim 0 for a (R, C) row-major 2D view.

    Each program handles one column index col. It walks down rows accumulating
    the product and stores each running product to the matching output slot.
    Linear address of (r, col) in the flattened row-major tensor is r*C + col.
    """
    col = tl.program_id(0)
    acc = tl.full((1,), 1.0, dtype=x_ptr.dtype.element_ty)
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
        # exactly R apart in row-major linear memory.
        R = shape[0]
        C = 1
        for d in shape[1:]:
            C *= d
        _cumprod_col_kernel[(C,)](x, out, R, C)
        return out
