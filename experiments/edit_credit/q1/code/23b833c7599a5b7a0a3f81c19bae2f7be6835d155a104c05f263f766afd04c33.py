import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # rank of each element: count of j where (x[j] < x[i]) or (x[j]==x[i] and j<i)
    # For each i, compute its rank via a loop over i
    for i in range(0, N):
        xi = tl.sum(tl.where(offs == i, x, 0.0), 0)
        # rank = number of elements strictly less than xi, plus number equal with smaller index
        less = tl.sum(tl.where((x < xi) & mask, 1, 0), 0)
        equal_before = tl.sum(tl.where((x == xi) & (offs < i) & mask, 1, 0), 0)
        rank = less + equal_before
        tl.store(out_ptr + rank, xi)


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
