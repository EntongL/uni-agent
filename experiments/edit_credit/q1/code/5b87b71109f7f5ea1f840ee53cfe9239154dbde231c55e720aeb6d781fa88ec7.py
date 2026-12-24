import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(X, Out, divisor, numel, BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; each loops tiles over the flattened tensor.
    prog = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(prog * BLOCK, numel, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(X + idx, mask=mask)
        q = tl.floor(x / divisor)
        r = x - q * divisor
        result = tl.where(r == 0.0, x, divisor)
        tl.store(Out + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_channels, divisor_channels, divisor):
        super(ModelNew, self).__init__()
        self.dividend_channels = dividend_channels
        self.divisor_channels = divisor_channels
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 8192
        _fmod_where_kernel[(256,)](x, out, self.divisor, numel, BLOCK=BLOCK)
        return out
