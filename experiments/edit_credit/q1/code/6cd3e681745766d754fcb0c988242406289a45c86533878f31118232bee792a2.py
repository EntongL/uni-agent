import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, Scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float('inf')) + Scalar
    # stable rank of each element (ties broken by index)
    less = tl.sum(tl.where(x[None, :] < x[:, None], 1, 0), axis=1)
    equal_before = tl.sum(tl.where((x[None, :] == x[:, None]) & (offs[None, :] < offs[:, None]), 1, 0), axis=1)
    rank = less + equal_before
    # scatter: each rank position takes the element whose rank equals it
    match = (rank[None, :] == offs[:, None]) & (offs[None, :] < N)
    result = tl.sum(tl.where(match, x[None, :], 0.0), axis=1)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = triton.next_power_of_2(n)
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=block)
        return out
