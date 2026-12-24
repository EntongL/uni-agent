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
    # pow(x, base) = exp(base * log(x)); exact for base==1 (==x) and base==2 (==x^2)
    v = tl.exp(base * tl.log(x))
    # clamp to the acos domain
    y = tl.minimum(tl.maximum(v, -1.0), 1.0)
    # acos(y) = 2 * asin(sqrt((1 - y) / 2))  for y in [-1, 1]
    z = tl.sqrt(tl.maximum(0.5 * (1.0 - y), 0.0))
    # asin(z) via Newton iteration on sin(t) - z = 0; the unique root in [0, pi/2]
    t = z + z * z * z * 0.16666666666666666  # series seed: t = z + z^3/6
    for _ in tl.static_range(12):
        s = tl.sin(t)
        c = tl.cos(t)
        t = t + (z - s) / c
    v = 2.0 * t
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
