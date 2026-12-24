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

    # full pairwise comparison network: for every fixed j, compare lane i against lane j.
    # after processing, lane i holds the (i+1)-th smallest value (ties broken by index).
    for j in tl.static_range(1, BLOCK_SIZE):
        jj = tl.full((), j, dtype=tl.int32)
        vj = tl.sum(tl.where(offs == jj, x, 0.0))
        ij = tl.sum(tl.where(offs == jj, ia, 0))
        vj = tl.full(BLOCK_SIZE, vj, dtype=x.dtype)
        ij = tl.full(BLOCK_SIZE, ij, dtype=ia.dtype)
        cond = (vj < x) | ((vj == x) & (ij < ia))
        # lane i (i<j) keeps min; lane j (i>j) keeps max
        new_x = tl.where(offs < jj, tl.minimum(x, vj), tl.maximum(x, vj))
        new_ia = tl.where(offs < jj, tl.where(cond, ij, ia), tl.where(cond, ia, ij))
        x = new_x
        ia = new_ia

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
