import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_rank_kernel(
    X,
    OUT,
    N: tl.constexpr,
):
    pid = tl.program_id(0)

    offs = tl.arange(0, N)
    x = tl.load(X + pid * N + offs)

    # ---- rank of each element under stable ascending order (value, index) ----
    # stable rank of element i = #j with (x[j] < x[i]) or (x[j]==x[i] and j < i)
    # Build the full NxN comparison in-register (N is small, e.g. 256).
    xv = x[:, None]           # (N,1) element i
    xj = x[None, :]           # (1,N) element j
    iv = offs[:, None]
    ij = offs[None, :]
    below = (xj < xv) | ((xj == xv) & (ij < iv))
    rank = tl.sum(below.to(tl.int32), 1)      # (N,) 0-based stable rank

    # ---- each output slot p receives the index i whose rank == p ----
    # rk is a permutation of 0..N-1; invert it: out[p] = i with rank[i]==p.
    # For each i, scatter offs[i] into position rank[i].
    # Do it by comparing rank matrix: M[i,p] = (rank[i]==p); out[p] = sum_i offs[i]*M[i,p]
    ranki = rank[:, None]      # (N,1)
    pofs = offs[None, :]       # (1,N)
    M = (ranki == pofs).to(tl.int32)   # (N,N)
    out = tl.sum(M * offs[:, None], 0)  # (N,)  -> out[p]
    tl.store(OUT + pid * N + offs, out.to(tl.int64))


@triton.jit
def _ge_mask_kernel(
    X,
    OUT,
    threshold,
    N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + pid * N + offs)
    r = x >= threshold
    tl.store(OUT + pid * N + offs, r)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        mask = torch.empty((M, N), device=x.device, dtype=torch.bool)
        sorted_indices = torch.empty((M, N), device=x.device, dtype=torch.int64)

        _argsort_rank_kernel[(M,)](
            x, sorted_indices, N
        )
        _ge_mask_kernel[(M,)](
            x, mask, float(self.threshold), N
        )

        return mask, sorted_indices
