import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    # Add `scalar` to every element of the (flattened) input and write the
    # globally sorted (ascending) values to out.  The whole operator runs in a
    # single Triton program: shifted values are loaded into registers and
    # ordered ascending with N-1 pairwise compare-and-swap passes (a stable
    # insertion sort), then stored.  Scalar positions are extracted with
    # tl.sum(tl.where(offs == k, v, 0.0)) so comparisons are scalar-vs-scalar.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    vals = vals + scalar

    for p in range(1, N):
        # value currently sitting at position p
        vp = tl.sum(tl.where(offs == p, vals, 0.0))
        for q in range(0, p):
            # compare vp against the element at position q; swap if strictly
            # smaller (strict comparison keeps the sort stable).
            cq = tl.sum(tl.where(offs == q, vals, 0.0))
            swap = vp < cq
            vals = tl.where(offs == q, tl.where(swap, vp, cq), vals)
            vals = tl.where(offs == p, tl.where(swap, cq, vp), vals)
            vp = tl.where(swap, cq, vp)

    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        scalar = self.scalar
        if torch.is_tensor(scalar):
            scalar = float(scalar.item())
        else:
            scalar = float(scalar)
        BLOCK = triton.next_power_of_2(N)
        _add_sort_kernel[(1,)](x, out, scalar, N, BLOCK=BLOCK)
        return out
