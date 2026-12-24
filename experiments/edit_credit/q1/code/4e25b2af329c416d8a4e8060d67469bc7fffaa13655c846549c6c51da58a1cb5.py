import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (reference.py) for a 2-D tensor ``x`` (B x N) and a scalar
# ``threshold``:
#
#     mask           = torch.ge(x, threshold)         -> bool (B x N)
#     sorted_indices = torch.argsort(x, dim=-1)       -> int64 (B x N), ascending,
#                                                        STABLE (ties keep index order)
#
# So ``sorted_indices[b, p]`` is the original column index ``i`` of the
# p-th smallest value of row ``b``.  ``torch.argsort`` (stable) is the ascending
# order by the key ``(x[i], i)`` (value first, then original index), which is
# exactly the stable rank
#
#     rank[i] = #{j : x[j] < x[i]}  +  #{j : x[j] == x[i] and j < i}
#
# and ``sorted_indices[b, rank[i]] = i``.
#
# Fresh, self-contained implementation for this episode.  The whole operator is
# in Triton; no PyTorch reduction/sort is used for the result.  Only the small
# per-element patterns that lower reliably on the target NPU backend are used:
# a per-element scalar ``xj = tl.load(...)`` compare, a per-position scalar
# select via ``tl.sum(tl.where(i == j, ...), axis=0)``, and elementwise
# comparisons.  Every live tile is a (N,) vector; no (N x N) value tile, no
# dynamic scalar loop, no tl.max(return_indices=...) -- all constructs that
# failed on this hardware in prior attempts.  The rank and scatter passes are
# split into two kernels so each one stays within the device's per-program
# uniform-data buffer.
# ---------------------------------------------------------------------------


@triton.jit
def _rank_kernel(x_ptr, mask_ptr, rank_ptr, threshold, N,
                 BLOCK_SIZE: tl.constexpr):
    """Per row: emit the comparison mask and the stable ascending rank of each
    element.  ``rank[i]`` is a permutation of {0..N-1}.
    """
    row = tl.program_id(0)
    base = row * N
    i = tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + base + i)                       # (N,) whole row once

    # elementwise comparison mask (per-element scalar op)
    tl.store(mask_ptr + base + i, xv >= threshold)

    # rank[i] = #{j : x[j] < x[i]} + #{j : x[j] == x[i] and j < i},
    # accumulated per-element over j (each step: one scalar load + two sum-of-
    # booleans; keeps only (N,) state live).
    less = tl.zeros((BLOCK_SIZE,), tl.int32)
    tie = tl.zeros((BLOCK_SIZE,), tl.int32)
    for j in tl.static_range(0, BLOCK_SIZE):
        xj = tl.load(x_ptr + base + j)                   # scalar value x[b, j]
        less += tl.sum((xv < xj).to(tl.int32), axis=0)
        tie += tl.sum(((xv == xj) & (i < j)).to(tl.int32), axis=0)
    tl.store(rank_ptr + base + i, less + tie)


@triton.jit
def _scatter_kernel(x_ptr, rank_ptr, out_ptr, N,
                    BLOCK_SIZE: tl.constexpr):
    """Per row: out[b, p] = the original index i whose stable rank == p.
    Exactly one i has rank == p, so this is a permutation and equals the stable
    ascending argsort.  Per-position scalar select via sum-of-one-hot.
    """
    row = tl.program_id(0)
    base = row * N
    i = tl.arange(0, BLOCK_SIZE)
    r = tl.load(rank_ptr + base + i)                     # (N,) rank values
    pos = tl.zeros((BLOCK_SIZE,), tl.int32)
    for p in tl.static_range(0, BLOCK_SIZE):
        pos = tl.sum(tl.where((r == p).to(tl.int32) * i, 0), axis=0)
    tl.store(out_ptr + base + i, pos.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        device = x.device

        mask = torch.empty((B, N), dtype=torch.bool, device=device)
        rank = torch.empty((B, N), dtype=torch.int32, device=device)
        sorted_indices = torch.empty((B, N), dtype=torch.int64, device=device)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _rank_kernel[(B,)](x, mask, rank, self.threshold, N,
                           BLOCK_SIZE=BLOCK_SIZE)
        _scatter_kernel[(B,)](x, rank, sorted_indices, N,
                              BLOCK_SIZE=BLOCK_SIZE)
        return mask, sorted_indices
