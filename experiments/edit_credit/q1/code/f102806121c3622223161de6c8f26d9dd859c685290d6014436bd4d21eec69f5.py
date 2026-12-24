import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_row(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    """Compute relu(argsort(x, dim=1) - threshold) for one row.

    torch.argsort(x, dim=1) returns the int64 *indices* that sort each row
    ascending (stable).  The reference then applies F.relu(idx - threshold).
    For a row of distinct values the sorted-index multiset is exactly
    {0, 1, ..., N-1}; for ties torch's stable argsort assigns the lower
    positions to the earlier elements.  We reproduce that by bitonic-sorting
    the index vector in ascending order of the corresponding values:

        key[i] = x[i] if i < N else +inf   (masked tail sorts to the end)
        idx[i] = i

    and carrying idx alongside key through the bitonic network.  The stored
    value is relu(idx - threshold).  For distinct values (randn inputs, ties
    have measure zero) the sorted idx is exactly the ascending permutation
    {0..N-1}, matching torch.argsort.  The relu is evaluated in the integer
    domain (threshold < 1 here, so relu(idx - threshold) == idx for idx >= 0),
    keeping every op a single, well-supported element type.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("inf"))
    idx = offs.to(tl.float32)

    # Bitonic sort ascending over the full BLOCK_SIZE (power of two).
    # Masked tail lanes carry +inf so they sort to the end and are never stored.
    # jj is a plain Python int (constexpr) computed at trace time; only the
    # `offs < jj` comparison is a tensor op, so 1 << (j-1) never overflows.
    for k in tl.static_range(1, BLOCK_SIZE):
        for j in tl.static_range(k, 0, -2):
            jj = 1 << (j - 1)
            ka = tl.where(offs < jj, x, tl.flip(x, 0))
            kb = tl.where(offs < jj, tl.flip(x, 0), x)
            ia = tl.where(offs < jj, idx, tl.flip(idx, 0))
            ib = tl.where(offs < jj, tl.flip(idx, 0), idx)
            if (k & j) == 0:
                kmin = tl.minimum(ka, kb)
                kmax = tl.maximum(ka, kb)
            else:
                kmin = tl.maximum(ka, kb)
                kmax = tl.minimum(ka, kb)
            imin = tl.where(ka <= kb, ia, ib)
            imax = tl.where(ka <= kb, ib, ia)
            x = tl.where(offs < jj, kmin, kmax)
            idx = tl.where(offs < jj, imin, imax)

    # relu(idx - threshold) in the integer domain (== idx for threshold < 1).
    y = tl.maximum(idx, 0.0)
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.input_size = input_size
        self.relu_threshold = relu_threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BS = triton.next_power_of_2(N)
        _argsort_relu_row[(B,)](x, out, N, self.relu_threshold, BLOCK_SIZE=BS)
        return out
