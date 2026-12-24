import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, Scalar, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float('inf')) + Scalar
    x = tl.sort(x)
    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 16
        while block < n:
            block *= 2
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=block)
        return out
