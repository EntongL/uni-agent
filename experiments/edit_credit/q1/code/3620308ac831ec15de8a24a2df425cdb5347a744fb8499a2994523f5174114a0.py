import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    vals = tl.math.erf(vals)
    # sort ascending via iterative selection using argmin
    # use a simple approach: compute sorted order via comparison counting
    # For small N (128), do a bitonic-like sort using tl.sort if available,
    # else manual. Use tl.sort on values and track indices.
    # We'll do: for each position, find argmin of remaining.
    # Simpler: use a selection sort loop.
    sorted_vals = tl.zeros((BLOCK,), dtype=vals.dtype)
    sorted_idx = tl.zeros((BLOCK,), dtype=tl.int32)
    remaining = vals
    active = tl.ones((BLOCK,), dtype=tl.int32)
    for i in tl.range(0, N):
        # find min among active
        masked = tl.where(active == 1, remaining, float('inf'))
        min_val = tl.min(masked)
        # find index of first min
        is_min = (masked == min_val) & (active == 1)
        # get the column index of first is_min
        min_col = tl.min(tl.where(is_min, cols, BLOCK))
        sorted_vals = tl.where(cols == i, min_val, sorted_vals)
        sorted_idx = tl.where(cols == i, min_col, sorted_idx)
        active = tl.where(cols == min_col, 0, active)
    tl.store(out_ptr + row * N + cols, sorted_vals, mask=mask)
    tl.store(idx_ptr + row * N + cols, sorted_idx, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((rows, N), device=x.device, dtype=torch.int32)
        _erf_sort_kernel[(rows,)](x, out, idx, N, BLOCK=N)
        return out, idx
