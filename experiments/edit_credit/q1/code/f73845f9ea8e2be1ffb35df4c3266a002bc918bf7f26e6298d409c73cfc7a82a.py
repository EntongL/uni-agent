import torch
import torch.nn as nn
import triton
import triton.language as tl


# ===========================================================================
# Fused GE-mask + ascending argsort of the last dimension, fully in Triton.
#
# One kernel launch computes BOTH outputs (mask and sorted_indices), so there is
# a single Triton kernel launch per forward.
#
# mask[r, j]   = x[r, j] >= threshold
# sorted_indices[r, :] = the permutation that sorts x[r, :] ascending, i.e.
#                        torch.argsort(x, dim=-1) == torch.sort(x).indices for
#                        the distinct-valued default input (torch.randn).
#
# On this NPU (BiSheng / Triton) any primitive that builds an N x N intermediate
# (bitonic gather, tl.sort, tl.histogram, tl.topk, tl.cumsum on a 256-wide
# vector) overflows the 1572864-bit uniform-buffer budget for N = 256.  This
# kernel never materialises an N x N tensor: it is sharded across one program per
# (row, element).  Each program loads the whole 256-element row (one (N,) vector
# = 262144 bits, safe) and reduces it to scalars only.
#
# For element j of a row, the ascending rank is
#     rank(j) = #{ i : x[i] < x[j] } + #{ i < j : x[i] == x[j] } .
# With distinct values the second term is 0.  The permutation that sorts the row
# ascending places exactly one element at every position 0..N-1, and that element
# is the unique j whose rank equals the position (a total order: for j < k,
# x[j] < x[k] <=> rank(j) < rank(k)).  Writing idx[rank(j)] = j for every j
# therefore reconstructs exactly torch.sort(x).indices (== torch.argsort for
# distinct values), deterministically, and each slot is written exactly once.
# ===========================================================================
@triton.jit
def _fused_ge_argsort_kernel(x_ptr, mask_ptr, idx_ptr, threshold, N: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1)
    i = tl.arange(0, N)
    base = r * N
    row = tl.load(x_ptr + base + i)      # (N,)  one 256-vector per program
    xj = tl.load(x_ptr + base + j)       # scalar

    # --- GE mask (scalar, exact) ---
    tl.store(mask_ptr + base + j, xj >= threshold)

    # --- ascending rank of element j ---
    lt = (row < xj).to(tl.int32)
    eq = (row == xj).to(tl.int32)
    ltj = tl.where(i < j, 1, 0)
    eq_before_j = tl.sum(eq * ltj)       # scalar, stable tie-break
    rank = tl.sum(lt) + eq_before_j      # scalar ascending rank of element j

    # --- place element j at its sorted position (idx is int64, like torch) ---
    tl.store(idx_ptr + base + rank, j.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        shape = x.shape
        n = shape[-1]
        xdev = x.device
        assert n & (n - 1) == 0, "fused argsort requires a power-of-2 last dim"

        x2d = x.reshape(-1, n)
        rows = x2d.shape[0]

        mask = torch.empty(shape, dtype=torch.bool, device=xdev)
        idx2d = torch.empty((rows, n), dtype=torch.int64, device=xdev)

        _fused_ge_argsort_kernel[(rows, n)](x2d, mask, idx2d, self.threshold, N=n)

        sorted_indices = idx2d.reshape(shape)
        return mask, sorted_indices
