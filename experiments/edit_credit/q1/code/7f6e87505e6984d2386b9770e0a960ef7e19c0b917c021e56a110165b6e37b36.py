import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(X, Out, divisor, offset, N, BLOCK: tl.constexpr):
    # single program owns the whole 1-D vector: load, fmod, inclusive cumsum
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = x - tl.floor(x / divisor) * divisor
    acc = tl.cumsum(y, axis=0) + offset
    tl.store(Out + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = max(16, triton.next_power_of_2(n))
        grid = lambda meta: (1,)
        _fmod_cumsum_kernel[grid](x, out, self.divisor, self.offset, n, BLOCK=block)
        return out
