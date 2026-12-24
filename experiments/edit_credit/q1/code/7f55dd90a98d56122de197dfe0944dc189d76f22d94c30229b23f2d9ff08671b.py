import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(X, Out, N, DIVISOR, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    for base in range(pid * BLOCK, N, total_programs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        quotient = tl.math.floor(x / DIVISOR)
        fmod = x - quotient * DIVISOR
        result = tl.where(fmod == 0.0, x, DIVISOR)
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
        grid = (256,)
        _fmod_where_kernel[grid](x, out, n, self.divisor, BLOCK=8192)
        return out
