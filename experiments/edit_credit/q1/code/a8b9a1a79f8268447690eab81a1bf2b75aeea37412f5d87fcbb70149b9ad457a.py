import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(x_ptr, out_ptr, n, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float64)
    x = x / divisor
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    result = 0.5 * x * (1.0 + tl.math.erf(x * 0.70710678118654752440))
    tl.store(out_ptr + offs, result.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, gelu_alpha):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _gelu_kernel[grid](x, out, n, self.divisor, BLOCK=BLOCK)
        return out
