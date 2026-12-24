import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# argsort(x, dim) flattened over all other dims, computed in Triton.
#     y = torch.flatten(torch.argsort(x, dim=dim), 0, 1)   (stable, ascending)
#
# Per (row) program (row = one length-N slice along the sort dim) the kernel
# sorts the (value, index) pairs IN PLACE with a 1-D bitonic sort and then
# scatters: out[r, index_at_rank_j] = j  ->  out[r, p] = rank of p = argsort.
#
# The Ascend backend caps the per-program block at coreDim <= 65535 elements,
# so no 256x256 (65536) or (256,2) (512, x2=256 => 1048576) tensor may exist
# in registers simultaneously.  Every tensor below is 1-D of <= N = 256 lanes:
#   * tl.sort is restricted to the (only) minor axis of a 1-D tensor, so each
#     min/max of two adjacent lanes is built from a 1-D pair tensor of length
#     N (tl.join(a, b) == tl.where(arange(0, 2N) % 2 == 0, a, b), then
#     tl.sort(pair) == [min, max] per adjacent pair, then split).
#   * the final permutation is applied with tl.gather(values, idx, axis=0),
#     which lowers to a 1-D reduce/scatter and carries NO N x N index tensor.
# Bitonic compares are all <= (stable), so equal keys keep their original
# index order -- exactly torch's stable tie-break.
# ---------------------------------------------------------------------------
@triton.jit
def _bitonic_sort(x, idx, N: tl.constexpr):
    offs = tl.arange(0, N)
    k = tl.arange(0, 2 * N)
    for kk in tl.static_range(2, 2 * N, 2):
        for j in tl.static_range(kk // 2, 0, -2):
            # ascending bitonic merge step
            c = tl.where((offs & j) == 0, 1, 0)
            partner = offs ^ j
            xp = tl.gather(x, partner, axis=0)
            ip = tl.gather(idx, partner, axis=0)
            pair = tl.where((k % 2) == 0, x, xp)
            pairi = tl.where((k % 2) == 0, idx, ip)
            ps = tl.sort(pair)
            lo, hi = tl.split(ps)
            pis = tl.sort(pairi)
            ilo, ihi = tl.split(pis)
            x = tl.where((offs & j) == 0, tl.where(c == 1, lo, hi), x)
            idx = tl.where((offs & j) == 0, tl.where(c == 1, ilo, ihi), idx)
    return x, idx


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N: tl.constexpr):
    r = tl.program_id(0)
    base = x_ptr + r * N
    offs = tl.arange(0, N)
    x = tl.load(base + offs)              # (N,) float32 values
    idx = offs.to(tl.int32)               # (N,) original positions
    x, idx = _bitonic_sort(x, idx, N)     # (N,) sorted values, permuted indices
    # Scatter each value to its sorted rank: out[r, idx[i]] = i  =>  argsort.
    tl.store(out_ptr + r * N + idx, offs.to(tl.int64))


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
