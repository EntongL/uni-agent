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
    # power step (general): v = x ** PWR
    v = tl.exp(tl.cast(PWR, tl.float32) * tl.log(x))
    # acos(v) = 2 * asin(sqrt(v)/2)  (valid for v in [0, 1])
    # Newton refine of g(s) = s - asin(t) with t = sqrt(v)/2:
    #   s <- s + c * (s - t),  c = sqrt(1 - s*s)
    t = tl.sqrt(tl.maximum(v, 0.0)) * 0.5
    s = t
    for _ in range(3):
        c = tl.sqrt(tl.maximum(1.0 - s * s, 0.0))
        s = s + c * (s - t)
    y = 2.0 * s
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
