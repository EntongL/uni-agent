import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(x_ptr, out_ptr, N, d,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # Remainder r = x - floor(x / d) * d.
    # d is a Python int (positive).  floor(x / d) == floor_div(x, d), so the
    # product floor(x / d) * d is exact and the subtraction matches the
    # library floor-remainder (r has the sign of x) bit-for-bit.
    q = tl.floor_div(x, d)
    r = tl.fma(q, -d, x)

    # rsqrt(r) = 1 / sqrt(r); r is in [0, d) so no overflow in sqrt.
    y = 1.0 / tl.sqrt(r)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, out, N, self.dividend, BLOCK_SIZE=BLOCK_SIZE)
        return out
