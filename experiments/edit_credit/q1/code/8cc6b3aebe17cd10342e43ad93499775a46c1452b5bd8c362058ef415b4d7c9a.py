import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    result = tl.zeros([BLOCK], dtype=x.dtype)
    for i in range(0, N):
        m = tl.min(x, 0)
        result = tl.where(offs == i, m, result)
        x = tl.where(x == m, float('inf'), x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _add_sort_kernel[(1,)](x, out, self.scalar, N, BLOCK=BLOCK)
        return out
