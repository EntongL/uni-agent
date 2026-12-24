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
    ax = tl.math.abs(x)                          # |x| (exact for floats)
    qax = tl.floor(ax / MODULUS)                 # trunc(|x|/m) toward 0
    q = tl.where(x < 0, -qax, qax)               # q = trunc(x/m) toward 0
    m = x - q * MODULUS                          # fmod(x, m) == x - trunc(x/m)*m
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
