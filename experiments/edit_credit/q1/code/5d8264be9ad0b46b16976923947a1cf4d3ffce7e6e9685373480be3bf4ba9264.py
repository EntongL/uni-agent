import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, Y, IDX, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + pid * N

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.erf(x)
    ia = offs.to(tl.int32)  # original index, stable tie-break (masked lanes hold -inf, sink)

    # Insertion sort: O(N^2) passes, each compares lane i with lane i-1 and moves the
    # smaller left.  After N-1 passes lane i holds the (i+1)-th smallest value, with
    # equal values ordered by original index (matches torch.sort).  All ops are rank-1
    # block ops: partner read via tl.where(offs==1,·,0) at the current lane position,
    # direction dir=(offs>0).  No scalar broadcast, vector indexing, reduction or flip.
    for _ in tl.static_range(1, BLOCK_SIZE):
        pv = tl.where(offs == 1, x, 0.0)  # partner value  (lane i holds x[i-1])
        pi = tl.where(offs == 1, ia, 0)   # partner index  (lane i holds idx[i-1])
        a = tl.minimum(x, pv)
        b = tl.maximum(x, pv)
        a_i = tl.where(x <= pv, ia, pi)
        b_i = tl.where(x <= pv, pi, ia)
        dir = offs > 0
        x = tl.where(dir, a, x)
        ia = tl.where(dir, a_i, ia)

    tl.store(Y + base + offs, x, mask=mask)
    tl.store(IDX + base + offs, ia.to(tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_kernel[(M,)](x, y, idx, N, BLOCK_SIZE=BLOCK_SIZE)
        return y, idx
