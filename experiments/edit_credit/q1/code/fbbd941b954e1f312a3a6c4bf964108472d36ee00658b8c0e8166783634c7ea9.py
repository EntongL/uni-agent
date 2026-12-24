import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # Abramowitz & Stegun 7.1.26, matches torch.nn.GELU's float32 erf to ~1e-7
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + p * ax)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _any_gelu_kernel(X, Bias, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK):
        cur = start + offs
        m = cur < N
        v = tl.load(X + base + cur, mask=m, other=0.0)
        nz = tl.where((v != 0.0) & m, 1, 0)
        acc = acc | tl.max(nz, axis=0)
    b = tl.load(Bias)
    x = tl.where(acc > 0, 1.0, 0.0) + b
    y = 0.5 * x * (1.0 + _erf(x * 0.70710678118654752440))
    tl.store(Out + pid, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _any_gelu_kernel[(B,)](x, self.bias, out, N, BLOCK=BLOCK)
        return out
