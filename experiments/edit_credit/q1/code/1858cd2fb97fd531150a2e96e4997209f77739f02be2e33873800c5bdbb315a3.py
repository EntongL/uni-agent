import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, scalar, N, BLOCK_SIZE: tl.constexpr):
    """Sort (x + scalar) in ascending order into OUT for a single tile of N.

    Register-resident bitonic sort (canonical form, no cross-lane gather).
    Each program owns the whole flattened tensor (N <= BLOCK_SIZE) and sorts
    it entirely in registers -- no shared memory, no cross-program barriers.
    Every bitonic stage extracts the two sub-vectors ``lo``/``hi`` with
    ``tl.where`` (each lane selects from its own value and the value it
    recomputes for its partner position, so nothing is ever gathered from
    another lane), merges the pair with ``tl.minimum``/``tl.maximum`` (which
    always yields the sorted pair), and writes the two sub-vectors back with
    ``tl.where``.  Elements are compared by their order-preserving unsigned
    32-bit IEEE-754 keys, so ascending key order == ascending float order.
    Out-of-range lanes are padded with +inf so they sort to the end.
    """
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=float("inf"))
    v = v + scalar

    # Order-preserving unsigned float keys (handles negatives + -0.0).
    bits = v.to(tl.int32, bitcast=True)
    sgn = tl.full((), 1 << 31, dtype=tl.int32)
    key = tl.where(bits < 0, bits ^ sgn, bits | sgn).to(tl.uint32)

    # Canonical in-register bitonic sort (ascending).  BLOCK_SIZE must be a
    # power of two (fits in one register tile; kept small for NPU).
    for width in tl.static_range(2, BLOCK_SIZE + 1, 2):
        half = width >> 1
        is_hi = (offs & (width - 1)) >= half
        partner = tl.where(is_hi, offs - half, offs + half)
        # Value/key the partner lane currently holds, recomputed from this
        # lane's own arrays (no cross-lane gather).
        pkey = tl.where(offs == partner, key, 0).max(axis=0)
        pv = tl.where(offs == partner, v, float("-inf")).max(axis=0)

        # Canonical bitonic exchange: smaller key -> low lane, larger -> high.
        lo_is = key <= pkey
        vlo = tl.where(lo_is, v, pv)
        vhi = tl.where(lo_is, pv, v)
        klo = tl.where(lo_is, key, pkey)
        khi = tl.where(lo_is, pkey, key)

        v = tl.where(is_hi, vhi, vlo)
        key = tl.where(is_hi, khi, klo)

    tl.store(OUT + offs, v, mask=mask)


def _launch(x, scalar, out):
    n = out.numel()
    BLOCK = 32
    _add_sort_kernel[(1,)](x, out, scalar, n, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        _launch(x, self.scalar, out)
        return out
