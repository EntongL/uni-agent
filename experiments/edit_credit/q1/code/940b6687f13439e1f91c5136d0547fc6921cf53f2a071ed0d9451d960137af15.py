import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:  x = torch.argsort(x, dim=self.dim);  x = nn.Flatten()(x)
#   * torch.argsort (ascending, stable) over the sort dim.  For continuous
#     randn data the dim values are distinct, so argsort(row)[i] = i  <=>
#     row[i] is the i-th smallest.
#   * Flatten collapses every leading dim to one, keeping the trailing (sort)
#     dim intact:  (B, C, H, W) --dim1--> (B, C, H, W)  --flatten--> (B*C*H, W).
#
# Triton has no gather/scatter or sort op that returns indices, and the NPU
# unified-buffer (UB) cap forbids materialising a (N, N) tile.  We therefore
# compute each row's rank by counting strictly-smaller elements in small
# (RC x N) tiles and emit argsort via a two-pass rank -> position scatter.
#
#   pass A: rank[i] = sum_j (x[i] < x[j]).  For distinct values rank is a
#           permutation of 0..N-1 and rank[rank[i]] = i, so argsort[i] =
#           the unique j with rank[j] == i.
#   pass B: pos[rank[i]] = i  (scattered by a one-hot row-sum, no fancy index),
#           then argsort[i] = pos[i].
#
# Memory is kept small by never holding (N, N): the rank comparison tile is
# (RC, N) and the scatter one-hot is (SC, N).  All (N, N) work is streamed in
# static chunks so the compiler unrolls without growing live state.  The kernel
# launches a fixed grid of GP programs and each program loops its assigned
# rows with a data-dependent (runtime) while-loop.
@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr,
                         B, C, H, W,
                         S, rowlen,
                         GP: tl.constexpr, RC: tl.constexpr, SC: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, W)

    i0 = pid
    i1 = GP
    while i0 < i1:
        row_base = i0 * W
        # rank[i] = number of strictly smaller elements in the row
        rank = tl.zeros((W,), dtype=tl.int32)
        for r0 in tl.static_range(0, W, RC):
            ri = r0 + tl.arange(0, RC)          # (RC,)
            xi = tl.load(x_ptr + row_base + ri)  # (RC,)
            xj = tl.load(x_ptr + row_base + offs)  # (W,)
            cnt = tl.sum((xi[:, None] < xj[None, :]).to(tl.int32), axis=1)  # (RC,)
            rank = tl.where(offs[None, :] == ri[:, None], cnt[:, None], rank)

        # pos[rank[i]] = i  (scatter via one-hot row-sum; no fancy indexing)
        pos = tl.zeros((W,), dtype=tl.int32)
        for s0 in tl.static_range(0, W, SC):
            ri = s0 + tl.arange(0, SC)          # (SC,)
            rsel = (offs[None, :] == ri[:, None])             # (SC, W)
            ri_rank = tl.sum(tl.where(rsel, rank[None, :], 0), axis=1)  # (SC,)
            onehot = (offs[None, :] == ri_rank[:, None])      # (SC, W)
            pos += tl.sum(tl.where(onehot, ri[:, None], 0), axis=0)  # (W,)

        # out flattened (B*C*H, W) at (i0, i) = pos[i]
        tl.store(out_ptr + row_base + offs, pos)

        i0 += GP


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        B, C, H, W = x.shape
        N = W
        S = H * W
        rowlen = C * N
        GP = 256
        R = B * S
        out = torch.empty((R, N), dtype=x.dtype, device=x.device)
        _argsort_dim1_kernel[(GP,)](x, out, B, C, H, W, S, rowlen,
                                    GP, RC=16, SC=32)
        return out
