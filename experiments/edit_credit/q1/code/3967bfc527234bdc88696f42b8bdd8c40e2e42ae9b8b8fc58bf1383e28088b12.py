import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(X, Out, DIVISOR, OFFSET, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = (x // DIVISOR).to(x.dtype)
    y = x - q * DIVISOR
    out = tl.cumsum(y, axis=0) + OFFSET
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _fmod_cumsum_kernel[(1,)](
            x, out, self.divisor, self.offset, n, BLOCK=BLOCK,
        )
        return out
