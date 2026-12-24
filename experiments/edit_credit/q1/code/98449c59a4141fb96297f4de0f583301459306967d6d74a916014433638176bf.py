import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N,
                     BLOCK: tl.constexpr):
    """Add `scalar` to every element of the (flattened) input and write the
    globally sorted (ascending) values to out.

    The whole operator runs in a single Triton program: the shifted values are
    loaded into registers, ordered ascending with N-1 pairwise
    compare-and-swap passes (a stable insertion sort), then stored.  This keeps
    the add + sort computation entirely inside Triton (tl.load / tl.store) with
    no torch fallback.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    vals = vals + scalar

    # Stable ascending sort: repeated compare-and-swap passes.  Each pass
    # inserts the element at position `p` into the already-sorted prefix
    # [0, p); a full pass over p = 1..N-1 fully sorts the block.
    for p in range(1, N):
        # value currently sitting at position p
        vp = tl.where(offs == p, vals, 0.0)
        vp = tl.sum(vp)
        for q in range(0, p):
            # compare vp against the element at position q and swap if vp is
            # strictly smaller (strict comparison keeps the sort stable).
            cq = tl.where(offs == q, vals, 0.0)
            cq = tl.sum(cq)
            swap = vp < cq
            vals = tl.where(offs == q, tl.where(swap, vp, cq), vals)
            vals = tl.where(offs == p, tl.where(swap, cq, vp), vals)
            vp = tl.where(swap, cq, vp)

    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        N = x.numel()
        # BLOCK is a power of two that comfortably covers N (grid stays small).
        BLOCK = 1
        while BLOCK < N:
            BLOCK *= 2
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        scalar = self.scalar
        if torch.is_tensor(scalar):
            scalar = float(scalar.item())
        else:
            scalar = float(scalar)
        _add_sort_kernel[(1,)](x, out, scalar, N, BLOCK=BLOCK)
        # torch.sort's default (dim=None) returns the globally sorted flat
        # tensor; return that contiguous buffer directly.
        return out
