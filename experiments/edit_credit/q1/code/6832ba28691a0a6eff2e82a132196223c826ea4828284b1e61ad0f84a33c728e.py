import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(X, Out, N, BLOCK: tl.constexpr, PWR: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    v = tl.exp(PWR * tl.log(x))
    v = tl.minimum(tl.maximum(v, 0.0), 1.0)
    # asin(v) via Taylor series about 0:
    # asin(v) = v + sum_{k>=1} c_k * v^(2k+1), c_k = prod_{i=1..k}(2i-1)/(2i)^2 / (2k+1)
    r = v * v
    term = v
    total = v
    c = 0.5  # coefficient c_1
    for k in range(1, 30):
        kk = k + 1
        c = c * (2 * k - 1) * (2 * k - 1) / (4 * k * k)
        term = term * r
        total = total + c * term
    y = 1.57079632679489661923 - total
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _pow_acos_kernel[grid](x, out, n, BLOCK=1024, PWR=self.power_base)
        return out
