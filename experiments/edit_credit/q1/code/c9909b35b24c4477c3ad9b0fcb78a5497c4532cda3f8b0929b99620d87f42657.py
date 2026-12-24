import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Out, N, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = tl.rsqrt(x)
    q = tl.floor(r / divisor)
    rem = r - q * divisor
    tl.store(Out + offs, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, out, N, float(self.divisor), BLOCK_SIZE=BLOCK_SIZE)
        return out
