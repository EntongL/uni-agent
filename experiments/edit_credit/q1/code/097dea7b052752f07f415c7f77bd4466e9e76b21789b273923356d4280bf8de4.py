import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(X, Out, N, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        fmod = tl.fmod(x, divisor)
        result = tl.where(fmod == 0.0, x, divisor)
        tl.store(Out + idx, result, mask=mask)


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
        _fmod_where_kernel[grid](
            x, out, n, self.divisor, BLOCK=1024,
        )
        return out
