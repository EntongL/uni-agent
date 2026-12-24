import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_f32(x):
    return tl.exp(0.5 * tl.log(x))


@triton.jit
def _acos(x):
    # Clamp input to valid domain for acos.
    t = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # Initial guess in radians.
    y = 1.5707963267948966 - 0.5 * t
    # Newton iterations solving cos(y) - t = 0.
    for _ in tl.static_range(6):
        c = tl.exp(1j * y)
        re = tl.real(c)
        im = tl.imag(c)
        denom = _sqrt_f32(re * re + im * im + 1e-30)
        c_re = re / denom
        c_im = im / denom
        y = y - (c_re - t) / c_im
    return y


@triton.jit
def _pow_acos_kernel(X, Out, N, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = _acos(tl.exp(tl.log(x) * base))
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
        _pow_acos_kernel[grid](x, out, n, self.power_base, BLOCK=BLOCK)
        return out
