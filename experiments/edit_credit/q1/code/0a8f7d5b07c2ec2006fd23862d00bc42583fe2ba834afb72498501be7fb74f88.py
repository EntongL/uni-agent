import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(x_ptr, out_ptr, N,
                            DIVIDEND,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.remainder(x, d) == x - d * floor(x / d)   (divmod truncation)
    r = x - tl.floor(x / DIVIDEND) * DIVIDEND
    # rsqrt: torch.rsqrt(negative) -> NaN, so use tl.math.rsqrt (1/sqrt), not tl.rsqrt (clamps)
    y = tl.math.rsqrt(r)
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
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](
            x, out, N,
            self.dividend,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
