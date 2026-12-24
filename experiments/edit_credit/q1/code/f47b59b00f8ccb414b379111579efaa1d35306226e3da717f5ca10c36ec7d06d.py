import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, scalar, N, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    vals = tl.load(X + idx, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Bubble sort: O(N^2) but fully unrollable for small N
    # We do N passes, each moving the largest unsorted element to its position
    for i in range(N):
        for j in range(N - 1 - i):
            # compare vals[j] and vals[j+1]
            a = tl.sum(tl.where(idx == j, vals, 0))
            b = tl.sum(tl.where(idx == j + 1, vals, 0))
            if a > b:
                # swap: set vals[j] = b, vals[j+1] = a
                vals = tl.where(idx == j, b, vals)
                vals = tl.where(idx == j + 1, a, vals)
    tl.store(Out + idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        block = 16
        while block < n:
            block *= 2
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=block)
        return out
