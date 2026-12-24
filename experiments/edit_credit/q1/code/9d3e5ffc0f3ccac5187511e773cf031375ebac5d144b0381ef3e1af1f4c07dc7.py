import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, Scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float('inf')) + Scalar
    # sort the loaded block via repeated min extraction
    result = tl.zeros([BLOCK], dtype=x.dtype)
    for i in tl.range(0, N):
        m = tl.min(tl.where(offs < N, x, float('inf')))
        result = tl.where(offs == i, m, result)
        # remove one occurrence of the min
        x = tl.where(x == m, float('inf'), x)
        x = tl.where(offs == i, float('inf'), x)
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
