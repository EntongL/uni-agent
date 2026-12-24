import torch
import triton
import triton.language as tl


@triton.jit
def _cs(v, i, j):
    """Compare-swap elements at positions i and j in vector v (ascending)."""
    a = tl.sum(tl.where(tl.arange(0, 8) == i, v, 0))
    b = tl.sum(tl.where(tl.arange(0, 8) == j, v, 0))
    lo = tl.minimum(a, b)
    hi = tl.maximum(a, b)
    v = tl.where(tl.arange(0, 8) == i, lo, v)
    v = tl.where(tl.arange(0, 8) == j, hi, v)
    return v


@triton.jit
def _add_sort_rows_kernel(x_ptr, out_ptr, n_rows, row_len, scalar, BLOCK: tl.constexpr):
    # Each program handles one row.
    # Load the row, add scalar, sort, store.
    row_idx = tl.program_id(0)
    row_start = row_idx * row_len
    offs = tl.arange(0, BLOCK)
    mask = offs < row_len
    vals = tl.load(x_ptr + row_start + offs, mask=mask, other=float('inf')) + scalar

    # Sort the row using bitonic sort network for up to 8 elements
    # k=2, j=1
    vals = _cs(vals, 0, 1)
    vals = _cs(vals, 2, 3)
    vals = _cs(vals, 4, 5)
    vals = _cs(vals, 6, 7)
    # k=4, j=2
    vals = _cs(vals, 0, 2)
    vals = _cs(vals, 1, 3)
    vals = _cs(vals, 4, 6)
    vals = _cs(vals, 5, 7)
    # k=4, j=1
    vals = _cs(vals, 0, 1)
    vals = _cs(vals, 2, 3)
    vals = _cs(vals, 4, 5)
    vals = _cs(vals, 6, 7)
    # k=8, j=4
    vals = _cs(vals, 0, 4)
    vals = _cs(vals, 1, 5)
    vals = _cs(vals, 2, 6)
    vals = _cs(vals, 3, 7)
    # k=8, j=2
    vals = _cs(vals, 0, 2)
    vals = _cs(vals, 1, 3)
    vals = _cs(vals, 4, 6)
    vals = _cs(vals, 5, 7)
    # k=8, j=1
    vals = _cs(vals, 0, 1)
    vals = _cs(vals, 2, 3)
    vals = _cs(vals, 4, 5)
    vals = _cs(vals, 6, 7)

    tl.store(out_ptr + row_start + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        row_len = x.shape[1]
        BLOCK = 1
        while BLOCK < row_len:
            BLOCK *= 2
        if BLOCK > 8:
            BLOCK = 8
        grid = (n_rows,)
        _add_sort_rows_kernel[grid](x, out, n_rows, row_len, self.scalar, BLOCK=BLOCK)
        return out
