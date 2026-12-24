import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    # Add `scalar` to every element of the (flattened) input and write the
    # globally sorted (ascending) values to out, in a single Triton program.
    # The whole operator is in Triton (tl.load / tl.store).  Sorting is an
    # iterative bottom-up merge sort: each pass extracts two adjacent half
    # runs (positions s+offs and s+width+offs, data-dependent index match) and
    # writes the merged (non-decreasing) run back in one pass.  After log2(N)
    # passes the whole block is ascending.  Padded slots are +inf so they sort
    # to the end and are masked out on store.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = x + scalar

    width = 1
    while width < BLOCK:
        for s in range(0, BLOCK, 2 * width):
            L = tl.sum(tl.where(offs == s + offs, x, 0.0))
            R = tl.sum(tl.where(offs == s + width + offs, x, 0.0))
            M = tl.minimum(L, R)
            x = tl.where(offs >= s, tl.where(offs < s + 2 * width, M, x), x)
        width = width * 2

    tl.store(out_ptr + offs, x, mask=mask)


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
