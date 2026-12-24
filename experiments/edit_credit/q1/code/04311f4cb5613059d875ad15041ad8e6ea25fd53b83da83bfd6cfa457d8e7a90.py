import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(X, Out, N, BLOCK: tl.constexpr, divisor):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, N, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        q = (x // divisor)
        r = x - divisor * q
        out = tl.where(r == 0.0, x, divisor)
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
        _fmod_where_kernel[grid](x, out, n, BLOCK=16384, divisor=self.divisor)
        return out
