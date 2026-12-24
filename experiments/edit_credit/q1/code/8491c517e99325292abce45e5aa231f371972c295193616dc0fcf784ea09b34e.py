import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, scalar, N, BLOCK_SIZE: tl.constexpr):
    # Load the whole (padded) vector, add the scalar, then merge-sort in
    # registers.  Out is written as the sorted values, mask limiting to N.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    x = x + scalar

    # --- merge sort (top-down, in-register) ---
    width = 1
    while width < BLOCK_SIZE:
        for s in range(0, BLOCK_SIZE, 2 * width):
            left = s
            right = s + width
            sel_l = (offs >= left) & (offs < left + width)
            sel_r = (offs >= right) & (offs < right + width)
            L = tl.where(sel_l, x, float("inf"))
            R = tl.where(sel_r, x, float("inf"))
            merged = tl.minimum(L, R)
            # rebuild the whole vector from the merged segment
            x = tl.where((offs >= left) & (offs < right + width), merged, x)
        width = width * 2

    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        scalar = self.scalar
        if isinstance(scalar, torch.Tensor):
            scalar = scalar.item()
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        out = torch.empty_like(x)
        if N > 0:
            BLOCK = triton.next_power_of_2(N)
            _add_sort_kernel[(1,)](x, out, scalar, N, BLOCK_SIZE=BLOCK)
        return out.reshape(shape)
