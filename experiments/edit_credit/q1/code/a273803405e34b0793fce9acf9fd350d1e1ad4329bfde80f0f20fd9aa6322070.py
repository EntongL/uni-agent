import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, N, Dividend, Divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = tl.fdiv(x, Dividend)
    s = tl.where(x >= 0, 1.0, -1.0)
    f = tl.floor(q)
    t = tl.maximum(f, tl.minimum(q, f + 1.0))
    r = x - t * Dividend
    r = tl.where(r == 0, 0.0, r * s)
    res = (r >= Divisor).to(x.dtype)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _fmod_ge_kernel[grid](
            x, out, n,
            self.dividend, self.divisor,
            BLOCK=block,
        )
        return out
