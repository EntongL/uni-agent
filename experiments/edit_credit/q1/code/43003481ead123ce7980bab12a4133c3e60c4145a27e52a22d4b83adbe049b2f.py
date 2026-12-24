import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(X, Out, N, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # pow(x, base) = exp(base * log(x))
    v = tl.exp(base * tl.log(x))
    # acos(y) = atan2(sqrt(1 - y*y), y), valid for y in [-1, 1]
    y = tl.minimum(tl.maximum(v, -1.0), 1.0)
    v = tl.atan2(tl.sqrt(tl.maximum(1.0 - y * y, 0.0)), y)
    tl.store(Out + offs, v, mask=mask)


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
            x, out, n, self.power_base, BLOCK=BLOCK,
        )
        return out
