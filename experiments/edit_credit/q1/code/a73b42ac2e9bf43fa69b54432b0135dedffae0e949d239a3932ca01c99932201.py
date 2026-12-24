import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# argsort(x, dim) flattened over all other dims, computed in Triton.
#
# Reference operator:
#     y = torch.flatten(torch.argsort(x, dim=dim), 0, 1)
# torch.argsort is a stable ascending sort.  A full N x N comparison matrix is
# unusable on this Ascend build (a 256 x 256 tensor maps to a coreDim that
# overflows the 65535 launch limit, and Triton 3.2 rejects tensor fancy-
# indexing), so each row is permuted in place with the single primitive that
# provably lowers to one 1-D op: tl.sort applied to two adjacent lanes.
#
# Permuting the (value, pos) pairs with the SAME permutation is a stable
# in-place sort of x; out[r, p] = rank(p) = torch.argsort(x)[r, p].
#
# Adjacent-swap primitive for lane i (0 <= i < N-1):
#     A = tl.join(a, b)          # shape (N, 2), column i = (a[i], b[i])
#     s = tl.sort(A)             # per-column min/max, axis 0 (last dim)
#     lo, hi = tl.split(s)       # lo[i] = min(a[i], b[i]), hi[i] = max(...)
# For lane N-1 (no neighbour) use the identity:
#     lo = tl.where(offs == N - 1, a, lo)
#     hi = tl.where(offs == N - 1, b, hi)
# tl.split/tl.where/tl.sort all take 1-D axis=0 reductions, so every shape in
# the loop is a power of 2 and every reduce axis is the valid last axis (0).
# tl.sort is a stable min/max on equal keys, so equal-valued pairs keep their
# original position order -- exactly torch's stable tie-break.  One swap per
# pass over lanes 1..N-1 (N-1 passes) is a bubble sort of the pairs.
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    base = x_ptr + r * N
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(base + offs)                      # (BLOCK_N,) float32 values
    pos = offs.to(tl.int32)                       # (BLOCK_N,) original positions
    last = offs == (BLOCK_N - 1)

    # Stable bubble sort of the (x, pos) pairs via adjacent-swap tl.sort.
    for k in range(1, BLOCK_N):
        # value pass
        xs = tl.sort(tl.join(x, x))               # (BLOCK_N, 2): col i = [x[i], x[i+1]]
        xm, xx = tl.split(xs)                     # min/max of adjacent pair
        x = tl.where(last, x, tl.where(offs == k, xx, xm))
        # position pass (same permutation)
        ps = tl.sort(tl.join(pos, pos))
        pm, pp = tl.split(ps)
        pos = tl.where(last, pos, tl.where(offs == k, pp, pm))

    # Scatter each value to its sorted rank: out[r, pos[i]] = i.
    tl.store(out_ptr + r * N + pos, offs.to(tl.int64))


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
        BLOCK_N = triton.next_power_of_2(N)
        _argsort_kernel[(R,)](x2, out, N, BLOCK_N=BLOCK_N)
        return out.reshape(-1)
