import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, scalar, BLOCK: tl.constexpr):
    for i in range(N):
        val = tl.load(X + i) + scalar
        j = i
        while j > 0 and tl.load(Out + (j - 1)) > val:
            tl.store(Out + j, tl.load(Out + (j - 1)))
            j = j - 1
        tl.store(Out + j, val)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _add_sort_kernel[(1,)](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
