import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, scalar, BLOCK: tl.constexpr):
    # Load the whole (flattened) vector, add scalar, sort, store.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x + scalar
    # Simple selection-sort over the BLOCK-wide vector.
    # We keep a running copy of the values and repeatedly pick the min.
    # Values: use a big value for masked-out lanes so they sink to the end.
    vals = tl.where(mask, x, float('inf'))
    for i in range(N):
        # find min index among remaining
        # mask out already-selected positions (< i)
        still = offs >= i
        mval = tl.where(still, vals, float('inf'))
        mval = tl.min(mval)
        # place it at position i
        vals = tl.where(offs == i, mval, vals)
    out_mask = offs < N
    tl.store(Out + offs, vals, mask=out_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        block = _next_pow2(n)
        grid = (1,)
        _add_sort_kernel[grid](x, out, n, self.scalar, BLOCK=block)
        return out
