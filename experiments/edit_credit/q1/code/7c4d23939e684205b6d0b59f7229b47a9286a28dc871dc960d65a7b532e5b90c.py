import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(X, Out, N, MODULUS, DIVISOR, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = tl.math.trunc(x / MODULUS)
    m = x - q * MODULUS
    y = m / DIVISOR
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = divisor
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _fmod_div_kernel[grid](
            x, out, n,
            self.modulus, self.divisor,
            BLOCK=BLOCK,
        )
        return out
