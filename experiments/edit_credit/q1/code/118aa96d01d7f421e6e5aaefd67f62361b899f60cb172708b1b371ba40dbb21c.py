import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(X, Out, N, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    fmod_res = tl.math.fmod(x, divisor)
    result = tl.where(fmod_res == 0.0, x, divisor)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_channels, divisor_channels, divisor):
        super(ModelNew, self).__init__()
        self.dividend_channels = dividend_channels
        self.divisor_channels = divisor_channels
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _fmod_where_kernel[grid](x, out, n, self.divisor, BLOCK=block)
        return out
