import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Out, N, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.rsqrt(x)
    # torch.remainder: result has the sign of the divisor (floor-based)
    r = y - divisor * tl.floor(y / divisor)
    tl.store(Out + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = ((n + block - 1) // block,)
        _rsqrt_remainder_kernel[grid](
            x, out, n, self.divisor, BLOCK=block,
        )
        return out
