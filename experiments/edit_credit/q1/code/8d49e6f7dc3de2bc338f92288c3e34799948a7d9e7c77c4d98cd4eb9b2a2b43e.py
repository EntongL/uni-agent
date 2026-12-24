import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(x_ptr, out_ptr, dividend, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # replicate torch.remainder (fmod + sign correction toward dividend)
    r = x - dividend * tl.floor(x / divisor)
    y = tl.rsqrt(r)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, out, self.dividend, self.divisor, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
