import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_mul_kernel(x_ptr, out_ptr, dividend, divisor, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = (x / divisor) * dividend
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _div_mul_kernel[grid](
            x, out, self.dividend, self.divisor, n, BLOCK=BLOCK
        )
        return out
