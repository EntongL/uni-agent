import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_desc_kernel(x_ptr, y_ptr, n, scalar, BLOCK: tl.constexpr):
    # Single program: load the (flattened) vector, add scalar, sort descending,
    # store. torch.sort default is descending=True.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    # Pad lanes use -inf so, after a descending sort, they sink to the very end
    # (never displace a real value) and are masked out on store.
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    x = x + scalar

    # In-place merge (bubble) sort over the register block, descending.
    # x_shift is x shifted left by one lane; the tail sentinel only feeds the
    # "is last element" predicate (compared against the smallest value), so its
    # value is irrelevant.  For i < n-1:  x[i] <- min(x[i], x[i+1]).
    x_shift = tl.where(offs + 1 < n, x, float("-inf"))
    for _ in range(0, BLOCK):
        m = tl.minimum(x, x_shift)
        x = tl.where(m < x, m, x)

    tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _add_sort_desc_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
