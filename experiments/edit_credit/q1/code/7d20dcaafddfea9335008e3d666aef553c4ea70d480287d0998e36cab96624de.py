import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, Out, Indices, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols)
    y = tl.math.erf(x)
    # sort ascending via iterative selection of argmin
    # use a simple approach: compute sorted order via comparison counts
    # For each element, its rank = number of elements strictly less + tie-break by index
    # rank_i = sum_j ( y_j < y_i ) + sum_j ( y_j == y_i and j < i )
    # We compute this with broadcasting within the block
    # y shape (N,). For each i, count j where y_j < y_i or (y_j == y_i and j < i)
    # Do it element-wise: for each i, compare against all j
    # This is O(N^2) but N=128 so it's fine
    # ranks[i] = sum over j of (y[j] < y[i]) + (y[j] == y[i] & j < i)
    # Use outer comparison
    less = tl.sum((y[:, None] < y[None, :]).to(tl.int32), axis=1)
    equal_less = tl.sum(((y[:, None] == y[None, :]) & (cols[None, :] < cols[:, None])).to(tl.int32), axis=1)
    ranks = less + equal_less
    # now scatter: Out[row, ranks[i]] = y[i], Indices[row, ranks[i]] = i
    tl.store(Out + row * N + ranks, y)
    tl.store(Indices + row * N + ranks, cols)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        indices = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        grid = (x.shape[0],)
        _erf_sort_kernel[grid](x, out, indices, N)
        return out, indices
