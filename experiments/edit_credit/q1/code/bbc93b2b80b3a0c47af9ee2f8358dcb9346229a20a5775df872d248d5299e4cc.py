import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(X, Out, N, base, exp, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.exp(exp * tl.log(x))
    y = tl.acos(y)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _pow_acos_kernel[grid](
            x, out, n, self.power_base, self.power_exponent, BLOCK=BLOCK,
        )
        return out
