import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + cols)
    vals = tl.math.erf(vals)
    # stable ascending sort via repeated argmin over values, breaking ties by index
    out = tl.zeros((N,), dtype=vals.dtype)
    idx = tl.zeros((N,), dtype=tl.int32)
    for i in range(N):
        m = tl.min(vals)
        # find first index achieving the min (stable)
        eq = (vals == m).to(tl.int32)
        # index of first eq
        first = tl.min(tl.where(eq == 1, cols, N))
        out = tl.where(cols == i, m, out)
        idx = tl.where(cols == i, first, idx)
        # remove this element by setting to +inf
        vals = tl.where(cols == first, float('inf'), vals)
    tl.store(out_ptr + row * N + cols, out)
    tl.store(idx_ptr + row * N + cols, idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        _erf_sort_kernel[(x.shape[0],)](x, out, idx, N=N)
        return out, idx.long()
