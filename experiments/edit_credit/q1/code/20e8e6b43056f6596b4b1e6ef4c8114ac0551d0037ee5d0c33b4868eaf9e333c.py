import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Y, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = tl.math.rsqrt(x)
    # remainder with non-negative result, matching torch.remainder
    rem = r - tl.floor(r / divisor) * divisor
    tl.store(Y + offs, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, y, float(self.divisor), N, BLOCK_SIZE=BLOCK_SIZE)
        return y
