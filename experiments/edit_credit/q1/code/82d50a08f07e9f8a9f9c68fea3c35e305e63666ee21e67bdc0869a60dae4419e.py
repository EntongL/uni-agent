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
# We use an exact lexicographic (value, index) ordering -- no scalar key that
# could lose value precision.  Element k strictly precedes element i iff
#
#     val[k] < val[i]   OR   (val[k] == val[i]  AND  k < i)
#
# val is float32 promoted to float64 (exact) and indices are exact, so the
# comparison reproduces torch's stable sort bit-for-bit.  rank[i] = the number
# of elements strictly preceding i = sorted position of original column i.
# idx is the inverse permutation: idx[rank[i]] = i, materialised with a
# [BLOCK, BLOCK] scatter + max-reduce.  Invalid (>= C) slots get +inf value so
# they never precede a valid element and are masked out of the store.
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    # float64 value, +inf for invalid slots so they sort last / never precede
    v = tl.load(x_ptr + row * C + offs, mask=mask, other=float("inf")).to(tl.float64)
    # outer matrices [i, k]: row i = element i, col k = element k
    vi = tl.broadcast_to(v[:, None], (BLOCK_SIZE, BLOCK_SIZE))
    vk = tl.broadcast_to(v[None, :], (BLOCK_SIZE, BLOCK_SIZE))
    ii = tl.broadcast_to(offs[:, None].to(tl.float64), (BLOCK_SIZE, BLOCK_SIZE))
    ik = tl.broadcast_to(offs[None, :].to(tl.float64), (BLOCK_SIZE, BLOCK_SIZE))
    # k strictly precedes i:  (vk < vi)  OR  (vk == vi  AND  ik < ii)
    precedes = (vk < vi) | ((vk == vi) & (ik < ii))
    # rank[i] = # { k : k precedes i }  (invalid k have +inf so never precede)
    rank = tl.sum(precedes.to(tl.int32), axis=1).to(tl.float64)
    # scatter INV[i,k] = i when rank[i]==k else -1 ; reduce (max) over i -> idx[k]
    inv = tl.where(rank[:, None] == offs[None, :].to(tl.float64), offs[:, None].to(tl.float64), -1.0)
    idx = tl.max(inv, axis=0)
    tl.store(out_ptr + row * C + offs, idx.to(tl.int64), mask=mask)


# ---------------------------------------------------------------------------
# elementwise sin: out = sin(float(index))
#
# torch.sin(int64 tensor) promotes to float64, computes, then returns float32
# for a float32 reference.  Here index is tiny (< BLOCK_SIZE) so the
# float64-vs-float32 conversion error is 0 and the only difference is the
# ~1-ulp float32 libm rounding.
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
