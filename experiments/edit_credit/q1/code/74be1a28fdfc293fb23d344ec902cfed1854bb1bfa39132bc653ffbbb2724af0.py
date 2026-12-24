import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(X, MASK, OUT, THRESH,
                       NROWS: tl.constexpr,
                       IB: tl.constexpr,
                       JB: tl.constexpr):
    # One program per input row (row b is the contiguous slice [b*NROWS, ...)).
    # Stable argsort by rank: rank[i] = #j with (x[j] < x[i]) or
    # ((x[j] == x[i]) and j < i).  Ties break by ascending original index,
    # exactly matching torch.argsort(kind="stable").  Every elementwise op here
    # is a float comparison or an int32-vs-int32 vector comparison (no scalar
    # integer compares); the rank-sum over JB is a tiny (IB,JB) reduction so the
    # basic block stays well under the unified-buffer budget.
    row = tl.program_id(0)
    base = row * NROWS
    for ib in range(0, NROWS, IB):
        i = ib + tl.arange(0, IB)
        xi = tl.load(X + base + i)
        tl.store(MASK + base + i, xi >= THRESH)
        rank = tl.zeros((IB,), dtype=tl.int32)
        for jb in range(0, NROWS, JB):
            j = jb + tl.arange(0, JB)
            xj = tl.load(X + base + j)
            lt = xj[None, :] < xi[:, None]
            eq = xj[None, :] == xi[:, None]
            jl = j[None, :] < i[:, None]
            a = (lt | (eq & jl)).to(tl.int32)
            rank += tl.sum(a, 1)
        tl.store(OUT + base + rank, i)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        nbatch, nfeat = x.shape
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        out = torch.empty_like(x)
        _ge_argsort_kernel[(nbatch,)](x, mask, out, self.threshold,
                                      NROWS=nfeat, IB=16, JB=16)
        return mask, out
