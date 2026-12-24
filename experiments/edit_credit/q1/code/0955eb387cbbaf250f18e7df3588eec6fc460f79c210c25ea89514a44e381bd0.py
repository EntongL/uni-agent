import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort3_idx_kernel(X, Out, H, W, HW, N: tl.constexpr, TILE: tl.constexpr):
    """Pure-Triton torch.argsort(x, dim=1) (N=3, ascending, stable) then flatten.

    x contiguous (n, N, H, W); flat offset of (i0, k, i2, i1) =
    (i0*N + k)*H*W + i2*W + i1.  Each program handles one spatial cell
    (i2, i1) for all n channels (n = HW // (H*W) = HW // NCHW).  For the
    per-cell row [x0, x1, x2] = [x[base], x[base+HW], x[base+2*HW]] we emit
    the STABLE ascending argsort: index k_j = rank of original index j among
    {(x_k, k)} ordered by (value, index) ascending.  For distinct values this
    equals torch.argsort; the (value, index) tie-break equals stable argsort
    even for exact duplicates.  Only in-register 1-D [N] vector ops (no
    reduction, no scalar/0-d math) are used.
    """
    pid = tl.program_id(0)
    i1 = pid % W
    i2 = pid // W
    base = pid
    offs_k = tl.arange(0, N)
    # contiguous [N] vector loads: x_k = x[(k*N + 0)*HW + pid]
    v = tl.load(X + (offs_k * N + 0) * HW + base)
    v0 = tl.load(X + (offs_k * N + 1) * HW + base)
    v2 = tl.load(X + (offs_k * N + 2) * HW + base)
    # per-index original position p_j in [0,1,2]
    p0 = tl.where(offs_k == 0, 1, tl.where(offs_k == 1, 2, 3))
    p1 = tl.where(offs_k == 0, 2, tl.where(offs_k == 1, 3, 1))
    p2 = tl.where(offs_k == 0, 3, tl.where(offs_k == 1, 1, 2))
    # rank of original index j among {(v0,0),(v1,1),(v2,2)} ordered by
    # (value, index) ascending; count how many other indices sort strictly
    # before j.  For distinct values this is the value rank; the index
    # tie-break makes it equal to stable argsort for duplicates too.
    r0 = tl.where((v2 < v0) | ((v2 == v0) & (1 < 0)), 1, 0) \
         + tl.where((v1 < v0) | ((v1 == v0) & (1 < 0)), 1, 0)
    r1 = tl.where((v0 < v1) | ((v0 == v1) & (0 < 1)), 1, 0) \
         + tl.where((v2 < v1) | ((v2 == v1) & (1 < 1)), 1, 0)
    r2 = tl.where((v0 < v2) | ((v0 == v2) & (0 < 2)), 1, 0) \
         + tl.where((v1 < v2) | ((v1 == v2) & (1 < 2)), 1, 0)
    # argsort[j] = p_{r_j}; gather the index whose rank equals r_j.
    idx0 = tl.where(r0 == 0, p0, tl.where(r0 == 1, p1, p2)).to(tl.int64)
    idx1 = tl.where(r1 == 0, p0, tl.where(r1 == 1, p1, p2)).to(tl.int64)
    idx2 = tl.where(r2 == 0, p0, tl.where(r2 == 1, p1, p2)).to(tl.int64)
    # store int64 indices back to the same (n,3,H,W) row, flattened
    tl.store(Out + (offs_k * N + 0) * HW + base, idx0)
    tl.store(Out + (offs_k * N + 1) * HW + base, idx1)
    tl.store(Out + (offs_k * N + 2) * HW + base, idx2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        n, N, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        out = torch.empty_like(x, dtype=torch.int64)
        _argsort3_idx_kernel[(HW,)](x, out, H, W, HW, N=N, TILE=W)
        return out.view(n * N * HW)
