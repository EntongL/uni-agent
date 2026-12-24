import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort1_kernel(x_ptr, out_ptr, scalar, R, C,
                      BLOCK_C: tl.constexpr):
    """Add `scalar` to every element and sort ascending along dim=1 (the
    column axis), independently for every row.  The whole operator runs in one
    Triton program: for each row a length-C tile is loaded into registers,
    ordered ascending with C-1 pairwise compare-and-swap passes (a stable
    insertion sort), then written back.  All computation is tl.load / tl.store.
    """
    r = tl.arange(0, BLOCK_C)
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
        BLOCK_C = 1
        while BLOCK_C < C:
            BLOCK_C *= 2
        out = torch.empty_like(x)
        scalar = self.scalar
        if torch.is_tensor(scalar):
            scalar = float(scalar.item())
        else:
            scalar = float(scalar)
        _add_sort1_kernel[(1,)](x, out, scalar, R, C, BLOCK_C=BLOCK_C)
        return out
