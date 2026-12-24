import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Out, N, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = tl.rsqrt(x)
    y = tl.fmod(r, tl.full([1], divisor, dtype=r.dtype))
    tl.store(Out + offs, y, mask=mask)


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
