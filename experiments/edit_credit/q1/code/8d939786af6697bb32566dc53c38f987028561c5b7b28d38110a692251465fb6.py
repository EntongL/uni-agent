import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, n, divisor, modulus, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # fmod(x, m) = x - m * trunc(x / m)  (truncation toward zero)
    q = tl.trunc(x / modulus)
    r = x - modulus * q
    y = r / divisor
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = float(divisor)
        self.modulus = float(modulus)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _fmod_div_kernel[grid](x, out, n, self.divisor, self.modulus, BLOCK=BLOCK)
        return out
