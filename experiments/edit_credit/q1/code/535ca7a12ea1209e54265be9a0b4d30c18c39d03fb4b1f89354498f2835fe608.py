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

    # ---- stable ascending argsort via rank inversion, O(N) registers ----
    # stable total order is (value, index). rank[i] = #j with x[j]<x[i]
    # plus #j with x[j]==x[i] and j<i. ranks are exactly 0..N-1.
    rank = tl.zeros((N,), tl.int32)
    for i in range(N):
        xi = tl.load(X + pid * N + i)
        less = tl.sum((x < xi).to(tl.int32))
        eq_before = tl.sum(((x == xi) & (offs < i)).to(tl.int32))
        rank = tl.where(offs == i, less + eq_before, rank)

    # ---- invert: out[p] = the unique i with rank[i] == p ----
    out = tl.zeros((N,), tl.int32)
    for p in range(N):
        ip = tl.sum(tl.where(rank == p, offs, 0))
        out = tl.where(offs == p, ip, out)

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
