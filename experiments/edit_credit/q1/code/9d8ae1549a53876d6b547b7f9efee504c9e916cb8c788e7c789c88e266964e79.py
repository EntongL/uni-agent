import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # Abramowitz & Stegun 7.1.26 polynomial approximation.
    # |approx - erf(x)| <= 1.5e-7 over the real line.
    sign = tl.where(x < 0, -1.0, 1.0)
    a = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496336) * t + 0.254829592) * t
    return sign * y * tl.exp(-(a * a))


@triton.jit
def _any_gelu_kernel(X, BIAS, OUT,
                     in_features,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * in_features
    acc = tl.zeros((BLOCK,), dtype=tl.int8)
    for off in tl.range(0, in_features, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < in_features
        v = tl.load(base + idx, mask=m, other=0)
        acc = tl.maximum(acc, tl.where(v != 0, 1.0, 0.0).to(tl.int8))
    any_val = tl.max(acc, axis=0).to(tl.float32)
    b = tl.load(BIAS).to(tl.float32)
    x = any_val + b
    out = x * 0.5 * (1.0 + _erf(x * 0.7071067811865476))
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 1), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _any_gelu_kernel[(batch,)](
            x, self.bias, out,
            self.in_features,
            BLOCK=BLOCK,
        )
        return out
