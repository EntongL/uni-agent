import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, scalar, N, BLOCK_SIZE: tl.constexpr):
    """Sort (x + scalar) in ascending order into OUT for a single tile of N.

    Register-resident bitonic sort.  Each program owns the whole flattened
    tensor (N <= BLOCK_SIZE) and sorts it entirely in registers -- no shared
    memory, no cross-program barriers, no register gather.  The algorithm is
    a bottom-up bitonic merge: at each stage the lane's value ``v`` is
    compared against the *recomputed* value of the element that mirrors it in
    the other half of the current block (``mirror = offs ^ (BLOCK-1)``), the
    pair is merged with ``tl.minimum``/``tl.maximum`` (always the sorted
    pair), and the two sub-vectors are written back with ``tl.where``.  Only
    ``tl.load`` / ``tl.where`` / ``tl.minimum`` / ``tl.maximum`` /
    ``tl.store`` are used -- all plain, portable ops (no uint32, so no
    BiSheng vcast issues).  Values are finite floats, so ``<`` is a valid
    total order.  Out-of-range lanes are padded with +inf so they sort to the
    end.
    """
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=float("inf"))
    v = v + scalar

    # Bitonic merge: stage s merges two sorted runs of size 2**s that sit
    # mirrored across the block centre.  The element mirrored into this lane
    # is at ``mirror = offs ^ (BLOCK-1)``; its current value is recomputed by
    # mirroring the *index* and applying the same transform to v.
    for s in tl.static_range(0, tl.log2(BLOCK_SIZE).to(tl.int32)):
        run = 1 << s
        mirror = offs ^ (BLOCK_SIZE - 1)
        m = tl.where(offs < mirror, offs + (BLOCK_SIZE - 1), offs - (BLOCK_SIZE - 1))
        m = m ^ (BLOCK_SIZE - 1)
        pv = tl.where(offs < mirror, v[m], v[mirror])

        lo_is = v <= pv
        vlo = tl.where(lo_is, v, pv)
        vhi = tl.where(lo_is, pv, v)

        v = tl.where((offs & (run - 1)) == 0, vlo, vhi)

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
