import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    # pure-DSL probes (no host ops); if these symbols are absent the compile
    # error names the next symbol, so we can enumerate the available API.
    a = tl.asin(x)
    b = tl.acos(x)
    c = tl.sinh(x)
    d = tl.tanh(x)
    e = tl.log2(x)
    f = tl.rsqrt(x)
    g = tl.exp2(x)
    h = tl.fma(a, b, c)
    tl.store(Out + offs, h, mask=m)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        _probe_kernel[(1,)](x, out, x.numel(), BLOCK=1024)
        return out
