import torch
import triton
import triton.language as tl


@triton.jit
def _sort_amin_minimum_kernel(X, Out, NROWS, NCOLS, DIM, BLOCK_INNER: tl.constexpr):
    # grid over the outer (non-reduced) dimension
    outer = tl.program_id(0)
    if DIM == 1:
        # reduce along columns (NCOLS); each program handles one row
        cols = tl.arange(0, BLOCK_INNER)
        mask = cols < NCOLS
        vals = tl.load(X + outer * NCOLS + cols, mask=mask, other=float('inf'))
        m = tl.min(vals)
        tl.store(Out + outer * NCOLS + cols, tl.minimum(vals, m), mask=mask)
    else:
        # reduce along rows (NROWS); each program handles one column
        rows = tl.arange(0, BLOCK_INNER)
        mask = rows < NROWS
        vals = tl.load(X + rows * NCOLS + outer, mask=mask, other=float('inf'))
        m = tl.min(vals)
        tl.store(Out + rows * NCOLS + outer, tl.minimum(vals, m), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        nrow, ncol = x.shape
        if self.dim == 1:
            outer_n = nrow
            inner_n = ncol
        else:
            outer_n = ncol
            inner_n = nrow
        block = triton.next_power_of_2(inner_n)
        _sort_amin_minimum_kernel[(outer_n,)](x, out, nrow, ncol, self.dim, BLOCK_INNER=block)
        return out
