import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort(X, Out, scalar, N, BLOCK_SIZE: tl.constexpr):
    # Single program: load the whole (padded) vector, add the scalar, then
    # selection-sort in registers tracking (value, original index) exactly.
    # Only 1D load/store, 1D tl.sum and 1D tl.min are used.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(X + offs, mask=mask, other=0.0) + scalar

    for i in range(0, N):
        # active positions are those with original index >= i
        active = offs >= i
        # current minimum value among active positions
        minv = tl.min(tl.where(active, v, float("inf")))
        # index of the smallest original position holding minv
        sel = active & (v == minv)
        cidx = tl.min(tl.where(sel, offs, BLOCK_SIZE))
        # place minv at position i
        v = tl.where(offs == i, minv, v)
        # mark the source position as consumed (sentinel)
        v = tl.where(offs == cidx, float("inf"), v)

    tl.store(Out + offs, v, mask=mask)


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
            _add_sort[(1,)](x, out, scalar, N, BLOCK_SIZE=BLOCK)
        return out.reshape(shape)
