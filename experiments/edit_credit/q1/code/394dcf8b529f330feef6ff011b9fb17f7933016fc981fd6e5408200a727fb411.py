import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(x_ptr, out_ptr, divisor, offset, n, BLOCK: tl.constexpr):
    # Load the whole (small) vector, compute fmod then inclusive cumsum along dim 0.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.fmod(x, divisor)
    acc = tl.cumsum(y, axis=0)
    out = acc + offset
    tl.store(out_ptr + offs, out, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = _next_pow2(n)
        _fmod_cumsum_kernel[(1,)](x, out, self.divisor, self.offset, n, BLOCK=BLOCK)
        return out
