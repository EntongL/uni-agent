import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # simple selection sort over the block
    for i in range(0, BLOCK):
        for j in range(i + 1, BLOCK):
            ii = tl.full([1], i, dtype=tl.int32)
            jj = tl.full([1], j, dtype=tl.int32)
            vi = tl.sum(tl.where(offs == ii, x, 0.0))
            vj = tl.sum(tl.where(offs == jj, x, 0.0))
            swap = vj < vi
            x = tl.where(offs == ii, tl.where(swap, vj, vi), x)
            x = tl.where(offs == jj, tl.where(swap, vi, vj), x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
