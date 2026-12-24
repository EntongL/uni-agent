import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(X, A, Out, N, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    a = tl.load(A + offs, mask=mask)
    y = tl.sqrt(1.0 - a * a)
    if base == 1:
        b = x
    elif base == 2:
        b = x * x
    else:
        b = tl.exp(base * tl.log(x))
    z = tl.sqrt(b * b)
    out = tl.fma(y, tl.sqrt(2.0) * 0.5, tl.minimum(0.0, z))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        a = torch.sqrt(1.0 - x * x)
        grid = (triton.cdiv(n, 256),)
        _pow_acos_kernel[grid](x, a, out, n, self.power_base, BLOCK=256)
        return out
