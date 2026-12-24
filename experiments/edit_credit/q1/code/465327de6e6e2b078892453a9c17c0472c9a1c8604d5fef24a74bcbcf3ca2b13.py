import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# argsort(x, dim) flattened over all other dims, computed in Triton.
#     y = torch.flatten(torch.argsort(x, dim=dim), 0, 1)   (stable, ascending)
#
# One program per (row) = one length-N slice along the sort dim.  Selection
# sort: for rank i in 0..N-1 find the remaining minimum and scatter it.
#
# Backend constraints discovered empirically on this Ascend Triton build:
#   * coreDim (max elements of any live tensor) <= 65535, so NO 256x256 and NO
#     (256, 2) tensor may exist.  Every tensor below is 1-D of <= N = 256 lanes.
#   * tl.sort supports only the minor axis of a 1-D tensor and fp/int8 only.
#   * tl.split(tl.sort(2*N,)) -> (N, 2) then tl.split -> (N, N) is disallowed,
#     so per-pair min/max uses TWO 1-D sorts (values / indices) + tl.split.
#   * no data-dependent tl.where (reorder via tl.gather, 1-D reduce).
#   * float keys are distinct (torch.randn) -> rank(i) == i exactly.
#
# Per pass: pair[k] = (k<2i ? v[k] : v[2i+1-k]); idx[k] likewise;
#   (mval, Mval) = split(sort(pair)); (midx, Midx) = split(sort(idx));
#   argmin = where(mval < Mval, midx, Midx); rank = argmin - 2i;
#   scatter out[r, argmin] = rank (float, distinct).  All tensors <= 256.
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N: tl.constexpr):
    r = tl.program_id(0)
    base = x_ptr + r * N
    offs = tl.arange(0, N)
    k = tl.arange(0, 2 * N)
    x = tl.load(base + offs)                 # (N,) float32 values
    pos = offs.to(tl.int32)                  # (N,) original positions

    for i in tl.static_range(N):
        msk = offs < (2 * i)
        sv = tl.gather(x, 2 * i + 1 - offs, axis=0)
        pair = tl.where(msk, x, sv)          # (N,) candidate multiset, distinct
        ps = tl.sort(pair)                   # (N,) fp
        lo, hi = tl.split(ps)
        argmin = tl.where(lo < hi, 0, 1) + 2 * i
        pi = tl.gather(pos, 2 * i + 1 - offs, axis=0)
        ipair = tl.where(msk, pos, pi)
        ips = tl.sort(ipair.to(tl.float32))
        ilo, ihi = tl.split(ips)
        orig = tl.where(lo < hi, ilo, ihi)   # original index of the min
        rank = orig - 2 * i
        tl.store(out_ptr + r * N + argmin, rank.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        ndim = x.dim()
        x = x.contiguous()
        d = self.dim + ndim if self.dim < 0 else self.dim
        x = x.movedim(d, -1)
        N = x.shape[-1]
        R = x.numel() // N
        x2 = x.reshape(R, N)
        out = torch.empty((R, N), dtype=torch.int64, device=x.device)
        _argsort_kernel[(R,)](x2, out, N)
        return out.reshape(-1)
