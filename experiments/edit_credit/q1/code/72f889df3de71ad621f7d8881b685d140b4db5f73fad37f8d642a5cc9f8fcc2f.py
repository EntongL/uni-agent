import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(x_ptr, out_ptr, dividend, n_elements, BLOCK_SIZE: tl.constexpr):
    # y = rsqrt( remainder(x, dividend) )
    # remainder follows torch.remainder (floor convention): x - d*floor(x/d).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    q = tl.floor_divide(x, dividend)
    rem = x - q * dividend
    y = tl.rsqrt(rem)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = float(dividend)

    def forward(self, x):
        dividend = float(self.dividend)
        n = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, out, dividend, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
