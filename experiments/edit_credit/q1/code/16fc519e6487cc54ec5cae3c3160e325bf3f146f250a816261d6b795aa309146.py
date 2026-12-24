import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(X, Out, N, DIVISOR, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.cdiv(N, BLOCK)
    for chunk in range(pid, total, nprog):
        base = chunk * BLOCK
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # fmod(a, b) == a - b * trunc(a / b); DIVISOR constant, no divide-by-zero
        q = tl.math.trunc(x / DIVISOR)
        r = x - q * DIVISOR
        out = tl.where(r == 0.0, x, DIVISOR)
        tl.store(Out + offs, out, mask=mask)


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
        _fmod_where_kernel[grid](x, out, n, self.divisor, BLOCK=32768, num_warps=32)
        return out
