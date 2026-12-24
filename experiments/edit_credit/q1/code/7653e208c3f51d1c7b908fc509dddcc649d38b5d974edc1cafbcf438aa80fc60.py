import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(X, Out, N, divisor, offset, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.fmod(x, divisor)
    total = tl.sum(y, axis=0)
    # exclusive prefix within this block
    prefix = tl.cumsum(y, axis=0) - y
    out = prefix + total + offset
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = triton.next_power_of_2(n)
        _fmod_cumsum_kernel[(1,)](x, out, n, self.divisor, self.offset, BLOCK=block)
        return out
