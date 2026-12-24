import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, R, C,
                     BLOCK_C: tl.constexpr):
    """Add `scalar` to every element, then sort ascending along the last axis
    (dim=1, the columns) independently for every row.

    This matches ``torch.sort(x)`` on a 2-D tensor, which sorts along the last
    dimension and returns only the values.  The whole operator runs in a single
    Triton program: for each row a length-C tile is loaded into registers with
    ``tl.load``, ordered ascending with C-1 insertion-sort passes, and written
    back with ``tl.store``.  The row loop is over a runtime R, so a single
    program handles every row of the tensor.
    """
    c = tl.arange(0, BLOCK_C)
    for row in range(0, R):
        base = x_ptr + row * C
        vals = tl.load(base + c, mask=c < C, other=float("inf"))
        vals = vals + scalar
        # stable ascending insertion sort over the C-length row tile
        for p in range(1, C):
            vp = tl.sum(tl.where(c == p, vals, 0.0))
            for q in range(0, p):
                cq = tl.sum(tl.where(c == q, vals, 0.0))
                swap = vp < cq
                vals = tl.where(c == q, tl.where(swap, vp, cq), vals)
                vals = tl.where(c == p, tl.where(swap, cq, vp), vals)
                vp = tl.where(swap, cq, vp)
        tl.store(out_ptr + row * C + c, vals, mask=c < C)


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        BLOCK_C = 16
        if C > 16:
            BLOCK_C = 32
        out = torch.empty_like(x)
        _add_sort_kernel[(1,)](x, out, self.scalar, R, C, BLOCK_C=BLOCK_C)
        return out
