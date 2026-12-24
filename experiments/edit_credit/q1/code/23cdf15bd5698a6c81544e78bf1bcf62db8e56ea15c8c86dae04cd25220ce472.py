import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # torch.erf
    y = tl.math.erf(vals)
    # sort ascending along the row, produce values and indices
    # use a simple selection via argsort-like approach with tl.sort
    sorted_vals = tl.sort(y)
    # compute indices: for each sorted position, find original index
    # do a stable argsort by comparing
    # Build indices by scanning: for each output position i, find the j
    # such that y[j] is the i-th smallest. Use a cumulative approach.
    # Simpler: use one-hot matching with tie-breaking by index.
    # Create a key that combines value and index for unique ordering.
    # We'll do a manual argsort using repeated min extraction is O(N^2) - too slow.
    # Instead use tl.sort on a combined representation isn't directly available.
    # Use the approach: for each element, count how many elements are smaller,
    # or equal with smaller index (for stability).
    # rank[i] = sum_j ( y[j] < y[i] ) + sum_j ( y[j] == y[i] and j < i )
    # Then scatter: out[rank[i]] = y[i], idx[rank[i]] = i
    # Compute rank via outer comparison
    # y shape [BLOCK], compare y[None, :] < y[:, None]
    less = tl.sum((y[None, :] < y[:, None]).to(tl.int32), axis=1)
    # equal with smaller index
    eq_less = tl.sum(((y[None, :] == y[:, None]) & (cols[None, :] < cols[:, None])).to(tl.int32), axis=1)
    rank = less + eq_less
    # scatter
    tl.store(out_ptr + row * N + rank, y, mask=mask)
    tl.store(idx_ptr + row * N + rank, cols, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _erf_sort_kernel[(x.shape[0],)](x, out, idx, N, BLOCK=BLOCK)
        return out, idx
