import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(X, Out, divisor, offset, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xf = x - divisor * tl.floor(x / divisor)
    acc = tl.cumsum(xf, axis=0)
    tl.store(Out + offs, acc + offset, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _fmod_cumsum_kernel[grid](x, out, self.divisor, self.offset, n,
                                  BLOCK=max(16, triton.next_power_of_2(n)))
        return out
