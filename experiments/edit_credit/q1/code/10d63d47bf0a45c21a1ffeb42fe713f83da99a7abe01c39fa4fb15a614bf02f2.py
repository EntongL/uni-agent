import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=float('inf')) + scalar
    sorted_vals = tl.sort(vals, descending=False)
    tl.store(Out + offs, sorted_vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[grid](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
