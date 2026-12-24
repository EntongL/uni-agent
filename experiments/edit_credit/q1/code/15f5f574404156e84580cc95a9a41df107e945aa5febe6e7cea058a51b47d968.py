import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Y, N, SCALAR, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    v = tl.load(X + offs, mask=m, other=float("inf"))
    v = v + SCALAR
    v = tl.sort(v)
    tl.store(Y + offs, v, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[(1,)](x, y, n, self.scalar, BLOCK=BLOCK)
        return y
