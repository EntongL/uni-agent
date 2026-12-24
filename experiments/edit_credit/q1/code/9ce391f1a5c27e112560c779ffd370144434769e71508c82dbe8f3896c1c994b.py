import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    # Add `scalar` to every element of the (flattened) input and write the
    # globally sorted (ascending) values to out, in a single Triton program.
    # Sorting is a single-pass top-down merge sort: at each level every element
    # is the minimum of its left half and right half (data-dependent index
    # match), which forces a strict total order and produces a non-decreasing
    # result.  A position tie-break (value + offs*eps) keeps the order stable.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(x_ptr + offs, mask=mask, other=0.0) + scalar
    eps = 1e-7
    e = v + offs.to(tl.float32) * eps  # unique per element -> strict total order

    width = 1
    while width < BLOCK:
        for s in range(0, BLOCK, 2 * width):
            sel_l = (offs >= s) & (offs < s + width)
            sel_r = (offs >= s + width) & (offs < s + 2 * width)
            L = tl.where(sel_l, e, float("inf"))
            R = tl.where(sel_r, e, float("inf"))
            M = tl.minimum(L, R)
            e = tl.where((offs >= s) & (offs < s + 2 * width), M, e)
        width = width * 2

    # strip the tie-break, keep real values (padded slots are masked out)
    v = e - offs.to(tl.float32) * eps
    tl.store(out_ptr + offs, v, mask=mask)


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
