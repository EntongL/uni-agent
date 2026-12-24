import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort0_kernel(x_ptr, out_ptr, scalar, R, C,
                      BLOCK_C: tl.constexpr):
    """Add `scalar` to every element and sort ascending along dim=0 (the row
    axis), independently for every column.  The whole operator runs in one
    Triton program: for each column a length-R tile is loaded into registers,
    ordered ascending with R-1 pairwise compare-and-swap passes (a stable
    insertion sort), then written back.  All computation is tl.load / tl.store.
    """
    r = tl.arange(0, BLOCK_C)
    c = tl.arange(0, BLOCK_C)
    for col in range(0, C):
        base = x_ptr + col
        vals = tl.load(base + r * C, mask=r < R, other=float("inf"))
        vals = vals + scalar
        # stable ascending insertion sort over the R-length column tile
        for p in range(1, R):
            vp = tl.sum(tl.where(r == p, vals, 0.0))
            for q in range(0, p):
                cq = tl.sum(tl.where(r == q, vals, 0.0))
                swap = vp < cq
                vals = tl.where(r == q, tl.where(swap, vp, cq), vals)
                vals = tl.where(r == p, tl.where(swap, cq, vp), vals)
                vp = tl.where(swap, cq, vp)
        tl.store(out_ptr + col + r * C, vals, mask=r < R)


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        BLOCK_C = 1
        while BLOCK_C < R:
            BLOCK_C *= 2
        out = torch.empty_like(x)
        scalar = self.scalar
        if torch.is_tensor(scalar):
            scalar = float(scalar.item())
        else:
            scalar = float(scalar)
        _add_sort0_kernel[(1,)](x, out, scalar, R, C, BLOCK_C=BLOCK_C)
        return out
