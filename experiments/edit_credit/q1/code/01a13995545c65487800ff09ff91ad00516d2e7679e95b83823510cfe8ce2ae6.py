import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, Out, Scalar, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, x + Scalar, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = triton.next_power_of_2(n)
        _add_kernel[(1,)](x, out, self.scalar, n, BLOCK=block)
        result, _ = torch.sort(out)
        return result
