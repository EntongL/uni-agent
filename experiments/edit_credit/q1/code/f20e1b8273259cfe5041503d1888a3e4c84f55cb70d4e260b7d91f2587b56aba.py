import torch
import triton
import triton.language as tl


@triton.jit
def _div_scale_kernel(X, DIVIDEND, DIVISOR, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ratio = tl.load(DIVIDEND) / tl.load(DIVISOR)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(OUT + offs, x * ratio, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 128
        grid = ((n + block - 1) // block,)
        _div_scale_kernel[grid](x, self.dividend, self.divisor, out, n, BLOCK=block)
        return out
