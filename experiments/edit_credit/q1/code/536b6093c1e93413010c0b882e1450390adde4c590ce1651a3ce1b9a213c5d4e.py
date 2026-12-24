import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_min_broadcast_kernel(X, Out, NROWS, NCOLS, DIM, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if DIM == 1:
        cols = tl.arange(0, BLOCK)
        mask = cols < NCOLS
        vals = tl.load(X + pid * NCOLS + cols, mask=mask, other=float('inf'))
        m = tl.min(vals)
        res = tl.minimum(vals, m)
        tl.store(Out + pid * NCOLS + cols, res, mask=mask)
    else:
        rows = tl.arange(0, BLOCK)
        mask = rows < NROWS
        vals = tl.load(X + rows * NCOLS + pid, mask=mask, other=float('inf'))
        m = tl.min(vals)
        res = tl.minimum(vals, m)
        tl.store(Out + rows * NCOLS + pid, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        nrow, ncol = x.shape
        if self.dim == 1:
            block = triton.next_power_of_2(ncol)
            _reduce_min_broadcast_kernel[(nrow,)](x, out, nrow, ncol, self.dim, BLOCK=block)
        else:
            block = triton.next_power_of_2(nrow)
            _reduce_min_broadcast_kernel[(ncol,)](x, out, nrow, ncol, self.dim, BLOCK=block)
        return out
