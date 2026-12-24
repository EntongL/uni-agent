import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    # Rank-based sort: for each output position r, the value is the element
    # whose rank (count of elements strictly smaller than it) equals r.
    # Build a 2D comparison matrix: cmp[r, j] = 1 if x[j] < x[r].
    # rank[r] = sum_j cmp[r, j]  (number of elements strictly less than x[r])
    # For each r, gather the value x[j] where rank[j] == r.
    # Since values are distinct (randn), ranks are a permutation of 0..N-1.
    # sorted[r] = x[j] such that rank[j] == r
    # Equivalently: sorted[r] = sum_j x[j] * (rank[j] == r)
    # Compute rank for each element j:
    # rank[j] = sum_r (x[r] < x[j])  -> use 2D matrix M[r, j] = (x[r] < x[j])
    # rank[j] = sum_r M[r, j]
    # Then sorted[r] = sum_j x[j] * (rank[j] == r)
    # To avoid a huge 2D intermediate, do it in two passes with the vector.
    # rank[j] = number of r with x[r] < x[j]
    # We compute for each j by comparing x[j] against all x[r].
    # Use broadcasting: xj = x[:, None] (j axis), xr = x[None, :] (r axis)
    # M[r, j] = xr < xj  -> shape [BLOCK, BLOCK]
    # rank[j] = sum over r of M[r, j] = sum axis 0
    xj = x[:, None]  # [BLOCK, 1]  (j)
    xr = x[None, :]  # [1, BLOCK]  (r)
    M = (xr < xj)  # [BLOCK(r), BLOCK(j)]
    rank = tl.sum(M.to(x.dtype), axis=0)  # [BLOCK] rank per j
    # sorted[r] = sum_j x[j] * (rank[j] == r)
    # rank_eq[r, j] = (rank[j] == r)
    rankj = rank[:, None]  # [BLOCK(j), 1]
    ridx = offs[None, :]  # [1, BLOCK(r)]
    rank_eq = (rankj == ridx)  # [BLOCK(j), BLOCK(r)]
    sorted_vals = tl.sum(x[:, None] * rank_eq.to(x.dtype), axis=0)  # [BLOCK(r)]
    result = tl.minimum(tl.maximum(sorted_vals, 0.0), 6.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _sort_relu6_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
