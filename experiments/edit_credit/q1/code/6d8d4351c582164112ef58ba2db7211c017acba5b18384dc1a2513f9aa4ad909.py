import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_where_kernel(x_ptr, out_ptr, N, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    fmod_res = x - divisor * tl.floor(x / divisor)
    cond = fmod_res == 0.0
    out = tl.where(cond, x, divisor)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_channels, divisor_channels, divisor):
        super().__init__()
        self.dividend_channels = dividend_channels
        self.divisor_channels = divisor_channels
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_where_kernel[grid](x, out, N, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
