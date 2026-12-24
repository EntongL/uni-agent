import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# argsort(dim=1) for a 2D contiguous tensor [R, C]
#
# torch.argsort(x, dim=1) returns idx[j] = original column index of the j-th
# smallest element in the row (stable: ties resolve to the smaller original
# index).
#
# NPU constraints observed: no float32 -> float64 cast, and a [BLOCK, BLOCK]
# tile overflows the uniform-data buffer.  So we use only [BLOCK, 1] vectors
# and float32 / int32 throughout.
#
# We repeatedly select the current minimum by an exact lexicographic
# (value, index) rule -- no scalar key, no precision loss:
#     mval = min(K)                          # smallest value
#     mi   = min( I where K == mval )        # smallest index among ties
#     winner = the unique slot with (K==mval) & (I==mi)
# At step j the winner's original index is written to idx[j] via a one-hot
# (offs == j); this reproduces torch.argsort' stable ordering bit-for-bit.
# Invalid (>= C) slots start at K=+inf / I=INT_MAX so they never win.
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    # [BLOCK, 1] float32 value, +inf for invalid slots so they never win
    K = tl.load(x_ptr + row * C + offs, mask=mask, other=float("inf"))
    K = tl.broadcast_to(K[:, None], (BLOCK_SIZE, 1))
    # [BLOCK, 1] int32 original index, INT_MAX for invalid slots
    I = tl.broadcast_to(tl.where(mask, offs, 2**31 - 1)[:, None], (BLOCK_SIZE, 1))
    # idx[j] = original index of the j-th smallest element
    idx = tl.zeros((BLOCK_SIZE, 1), tl.int32)
    for j in range(0, BLOCK_SIZE):
        mval = tl.min(K, axis=0)                       # smallest value (scalar)
        candI = tl.where(K == mval, I, 2**31 - 1)      # index among ties
        mi = tl.min(candI, axis=0)                     # smallest index (scalar)
        hit = (K == mval) & (I == mi)                  # unique winner slot
        idx = tl.where(offs[:, None] == j, mi, idx)    # idx[j] = winner index
        K = tl.where(hit, float("inf"), K)             # remove winner
        I = tl.where(hit, 2**31 - 1, I)
    tl.store(out_ptr + row * C + offs, tl.reshape(idx, (BLOCK_SIZE,)).to(tl.int64), mask=mask)


# ---------------------------------------------------------------------------
# elementwise sin: out = sin(float(index))
#
# torch.sin(int64 tensor) promotes to float and computes sin.  Here index is
# tiny (< BLOCK_SIZE) so the only difference from the reference is the ~1-ulp
# libm rounding.
# ---------------------------------------------------------------------------
@triton.jit
def _sin_kernel(idx_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    ix = tl.load(idx_ptr + offs, mask=m)
    y = tl.sin(ix.to(tl.float32))
    tl.store(out_ptr + offs, y, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        R, C = x.shape
        idx = torch.empty((R, C), dtype=torch.int64, device=x.device)
        _argsort_kernel[(R,)](x, idx, C, BLOCK_SIZE=C)
        out = torch.empty((R, C), dtype=torch.float32, device=x.device)
        n = R * C
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _sin_kernel[grid](idx, out, n, BLOCK_SIZE=BLOCK)
        return out
