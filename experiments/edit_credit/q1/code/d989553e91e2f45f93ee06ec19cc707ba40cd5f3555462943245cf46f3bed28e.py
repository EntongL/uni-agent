import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # fmod (IEEE remainder, sign of dividend): x - floor(x / d) * d
    r = x - tl.floor(x / divisor) * divisor
    res = tl.where(r == 0.0, x, divisor)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_channels, divisor_channels, divisor):
        super().__init__()
        self.dividend_channels = dividend_channels
        self.divisor_channels = divisor_channels
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_where_kernel[grid](x, out, self.divisor, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
