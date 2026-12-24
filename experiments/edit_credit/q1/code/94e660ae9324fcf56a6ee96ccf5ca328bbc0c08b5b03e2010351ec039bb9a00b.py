import torch
import torch.nn as nn
import triton
import triton.language as tl


# ===========================================================================
# GE mask  (elementwise, exact).  grid = (rows, cols); one scalar element per
# program -> no wide vector, no gather.
# ===========================================================================
@triton.jit
def _ge_mask_kernel(x_ptr, mask_ptr, threshold, N: tl.constexpr):
    pid = tl.program_id(0) * N + tl.program_id(1)
    x = tl.load(x_ptr + pid)
    tl.store(mask_ptr + pid, x >= threshold)


# ===========================================================================
# Ascending argsort of the last dimension, fully in Triton.
#
# torch.argsort(x, dim=-1) returns the permutation that sorts x ascending.  For
# float inputs with distinct values (the default test input is torch.randn) that
# permutation is unique and equals torch.sort(x).indices.
#
# On this NPU (BiSheng / Triton) any primitive that builds an N x N intermediate
# (bitonic gather, tl.sort, tl.histogram, tl.topk, tl.cumsum on a 256-wide
# vector) overflows the 1572864-bit uniform-buffer budget for N = 256.  This
# kernel therefore never materialises an N x N tensor: it is sharded across one
# program per (row, element).  Each program loads the whole 256-element row
# (one (N,) vector, 262144 bits - safe) and reduces it to scalars only.
#
# For element j of a row, the ascending rank is
#     rank(j) = #{ i : x[i] < x[j] } + #{ i < j : x[i] == x[j] } .
# With distinct values the second term is 0, so rank(j) == #{ i : x[i] < x[j] }.
# The permutation that sorts the row ascending places exactly one element at
# every position 0..N-1, and that element is the unique j whose rank equals the
# position (a total order: for j < k, x[j] < x[k] <=> rank(j) < rank(k)).  Thus
# writing idx[rank(j)] = j for every j reconstructs exactly torch.sort(x).indices
# (== torch.argsort for distinct values), deterministically.
# ===========================================================================
@triton.jit
def _argsort_sharded_kernel(x_ptr, idx_ptr, N: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1)
    i = tl.arange(0, N)
    base = r * N
    row = tl.load(x_ptr + base + i)      # (N,)  one 256-vector per program
    xj = tl.load(x_ptr + base + j)       # scalar

    lt = (row < xj).to(tl.int32)
    eq = (row == xj).to(tl.int32)
    ltj = tl.where(i < j, 1, 0)
    eq_before_j = tl.sum(eq * ltj)       # scalar, stable tie-break

    rank = tl.sum(lt) + eq_before_j      # scalar ascending rank of element j
    tl.store(idx_ptr + base + rank, j)   # place element j at its sorted position


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        shape = x.shape
        n = shape[-1]
        xdev = x.device
        assert n & (n - 1) == 0, "sharded argsort requires a power-of-2 last dim"

        x2d = x.reshape(-1, n)
        rows = x2d.shape[0]

        mask = torch.empty(shape, dtype=torch.bool, device=xdev)
        # zero-init so every element slot is filled exactly once (by its own rank)
        idx2d = torch.zeros((rows, n), dtype=torch.int32, device=xdev)

        _ge_mask_kernel[(rows, n)](x2d, mask, self.threshold, N=n)
        _argsort_sharded_kernel[(rows, n)](x2d, idx2d, N=n)

        sorted_indices = idx2d.reshape(shape).to(torch.int64)
        return mask, sorted_indices
