import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Y, DIVISOR, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = tl.math.rsqrt(x)
    q = tl.floor(r / DIVISOR)
    res = r - q * DIVISOR
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        N = x.numel()
        x_flat = x.reshape(-1)
        y = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x_flat, y, self.divisor, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(x.shape)
