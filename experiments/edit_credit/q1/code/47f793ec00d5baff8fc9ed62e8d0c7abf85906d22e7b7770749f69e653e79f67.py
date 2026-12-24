import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + cols)
    vals = tl.erf(vals)
    # stable-ish ascending sort via counting over ranks
    # use a simple selection: for each output position, find min of remaining
    # N is small (128); do iterative argmin
    result = tl.zeros([N], dtype=vals.dtype)
    remaining = tl.full([N], 1, dtype=tl.int32)
    for i in range(N):
        # mask out already-picked
        m = tl.where(remaining == 1, vals, float('inf'))
        minval = tl.min(m)
        # index of first occurrence of minval among remaining
        is_min = (m == minval) & (remaining == 1)
        # pick smallest column index where is_min
        pick = tl.min(tl.where(is_min, cols, N))
        result = tl.where(cols == i, minval, result)
        tl.store(out_ptr + row * N + i, minval)
        tl.store(idx_ptr + row * N + i, pick)
        remaining = tl.where(cols == pick, 0, remaining)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((rows, cols), device=x.device, dtype=torch.int32)
        _erf_sort_kernel[(rows,)](x, out, idx, cols)
        return out, idx
