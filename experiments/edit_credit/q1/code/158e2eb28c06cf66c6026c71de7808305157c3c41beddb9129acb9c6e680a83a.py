import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_div_kernel(x_ptr, out_ptr, n, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * tl.sigmoid(x)
    y = y / divisor
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, divisor_const):
        super().__init__()
        self.divisor = divisor
        self.divisor_const = divisor_const

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _silu_div_kernel[grid](x, out, n, self.divisor_const, BLOCK=BLOCK)
        return out
