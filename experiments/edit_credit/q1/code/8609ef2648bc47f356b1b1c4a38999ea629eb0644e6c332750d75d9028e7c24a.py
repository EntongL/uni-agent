import torch
import triton
import triton.language as tl


@triton.jit
def _div_mul_kernel(X, Out, Dividend, Divisor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    d = tl.load(Dividend)
    s = tl.load(Divisor)
    y = (d / s) * x
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _div_mul_kernel[grid](x, out, self.dividend, self.divisor, n, BLOCK=128)
        return out
