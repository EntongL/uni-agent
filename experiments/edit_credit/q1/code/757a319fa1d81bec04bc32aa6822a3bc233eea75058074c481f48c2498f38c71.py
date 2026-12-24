import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # Selection sort: repeatedly extract the minimum into position i.
    for i in tl.range(0, BLOCK):
        active = (offs >= i)
        cand = tl.where(active, x, float('inf'))
        minval = tl.min(cand)
        is_min = (cand == minval) & active
        min_idx = tl.min(tl.where(is_min, offs, BLOCK))
        vi = tl.sum(tl.where(offs == i, x, 0.0))
        x = tl.where(offs == i, minval, x)
        x = tl.where(offs == min_idx, vi, x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _add_sort_kernel[(1,)](x, out, n, float(self.scalar), BLOCK=BLOCK)
        return out
