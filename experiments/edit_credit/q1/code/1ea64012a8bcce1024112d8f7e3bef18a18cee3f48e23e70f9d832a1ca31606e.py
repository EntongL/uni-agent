import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    # Single-program kernel: load the whole (small) vector, add the scalar,
    # then produce the ascending sort.
    #
    # Only elementwise ops, reductions (tl.min/tl.argmax/tl.sum) and tl.gather
    # are used.  A per-element full-array reduction loop is too heavy to
    # compile here, so the sort is done by building a *permutation* with an
    # O(n) selection loop over cheap scalar reductions, then scattering the
    # values with tl.gather.  tl.gather does not depend on any scan order, so
    # the final ordering is exact regardless of how tl.cumsum scans.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0) + scalar

    # Sentinel (positive infinity) so masked-off lanes are never selected.
    v = tl.where(mask, x, float("inf"))

    # perm[i] = index of the i-th smallest element (selection sort on the
    # permutation).  All per-iteration work is scalar reduction + elementwise.
    perm = tl.zeros((BLOCK,), dtype=tl.uint32)
    for i in tl.static_range(BLOCK):
        idx = tl.argmax(v, 0)
        perm = tl.where(offs == i, idx.to(tl.uint32), perm)
        # Remove the selected lane for the next iteration.
        v = tl.where(offs == idx, float("inf"), v)

    # Scatter the values by the permutation (exact, scan-order independent).
    y = tl.gather(x, perm, 0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 128
        out = torch.empty_like(x)
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
