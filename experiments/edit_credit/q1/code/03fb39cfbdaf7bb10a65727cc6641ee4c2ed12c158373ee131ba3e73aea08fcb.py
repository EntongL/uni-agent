import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, scalar, N, BLOCK_SIZE: tl.constexpr):
    """Sort (x + scalar) in ascending order into OUT for a single tile of N.

    Register-resident odd-even transposition sort.  Each program owns the
    whole flattened tensor (N <= BLOCK_SIZE) and sorts it entirely in
    registers -- no shared memory, no cross-program barriers.  Each step
    exchanges adjacent lanes using ``tl.gather`` (portable across backends)
    and the canonical adjacent exchange: the smaller value moves to the lower
    lane and the larger to the upper lane.  Values are finite floats, so
    ordinary float ``<`` is a valid total order.  Out-of-range lanes are
    padded with +inf so they sort to the end.
    """
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=float("inf"))
    v = v + scalar

    # Odd-even transposition sort: BLOCK_SIZE - 1 steps, each a full pass of
    # parallel adjacent-lane exchanges.  step k exchanges lanes (2k, 2k+1)
    # (even) or (2k-1, 2k) (odd).  tl.gather moves a neighbour's element into
    # this lane; the canonical exchange routes the smaller value to the low
    # lane and the larger value to the high lane.
    for step in tl.static_range(0, BLOCK_SIZE - 1):
        if step % 2 == 0:
            partner = offs + 1
            is_low = (offs % 2) == 0
        else:
            partner = offs - 1
            is_low = (offs % 2) == 1

        pv = tl.gather(v, partner, axis=0)

        # Canonical adjacent exchange (compare by value; ties are fine).
        lo_is = v <= pv
        vlo = tl.where(lo_is, v, pv)
        vhi = tl.where(lo_is, pv, v)

        v = tl.where(is_low, vlo, vhi)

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
