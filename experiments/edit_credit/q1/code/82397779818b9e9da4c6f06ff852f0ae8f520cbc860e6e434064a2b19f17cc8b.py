import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, scalar, N, BLOCK_SIZE: tl.constexpr):
    """Sort (x + scalar) in ascending order into OUT for a single tile of N.

    Register-resident bitonic sort whose cross-lane exchange reads the
    partner lane's current value through a masked global-memory read
    (``tl.load``) rather than a register gather.  Each program owns the whole
    flattened tensor (N <= BLOCK_SIZE).  Only ``tl.load`` / ``tl.where`` /
    ``tl.minimum`` / ``tl.maximum`` / ``tl.store`` are used -- all plain,
    portable ops.  Elements are compared by their order-preserving unsigned
    32-bit IEEE-754 keys, so ascending key order == ascending float order.
    Out-of-range lanes are padded with +inf so they sort to the end.

    The canonical exchange keeps the *value* in the register and the
    *key* in a separate register; each stage publishes both to OUT (key as an
    int32 bitcast) so the next stage's partner can read them.  Within every
    partner pair the lower index updates before the higher one, so the masked
    read (offs < partner) always sees the partner's latest value.
    """
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=float("inf"))
    v = v + scalar

    # Order-preserving unsigned float keys (handles negatives + -0.0).
    bits = v.to(tl.int32, bitcast=True)
    sgn = tl.full((), 1 << 31, dtype=tl.int32)
    key = tl.where(bits < 0, bits ^ sgn, bits | sgn).to(tl.uint32)

    for width in tl.static_range(2, BLOCK_SIZE + 1, 2):
        half = width >> 1
        is_hi = (offs & (width - 1)) >= half
        partner = tl.where(is_hi, offs - half, offs + half)

        pkey = tl.load(OUT + partner, mask=offs < partner, other=0)
        pv = tl.load(OUT + partner, mask=offs < partner, other=float("inf"))

        # Canonical bitonic exchange: smaller key -> low lane, larger -> high.
        lo_is = key <= pkey
        vlo = tl.where(lo_is, v, pv)
        vhi = tl.where(lo_is, pv, v)
        klo = tl.where(lo_is, key, pkey)
        khi = tl.where(lo_is, pkey, key)

        # Commit the exchange to the registers, then publish for the next
        # stage's partner read (key stored as an int32 bitcast).
        v = tl.where(is_hi, vhi, vlo)
        key = tl.where(is_hi, khi, klo)
        tl.store(OUT + offs, v)
        tl.store(OUT + offs, key.to(tl.int32, bitcast=True))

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
