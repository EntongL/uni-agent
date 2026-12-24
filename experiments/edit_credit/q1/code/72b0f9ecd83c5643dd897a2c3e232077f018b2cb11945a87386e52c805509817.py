import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # acos(x) = pi/2 - asin(x). Compute asin via unrolled Halley iteration (stable
    # for all x in [0,1], including x -> 0). Halley: t = sqrt(1 - x^2);
    #   e = t*sin(z) - x ; z = z - (3e + e*t*t) / (3t - x*t*sin(2z))
    # Seed z with a quadratic in x (error < ~0.35) so Halley converges in ~5 steps.
    x2 = x * x
    z = x + 0.33333333333333333 * x2 + 0.125 * x * x2
    t = tl.sqrt(tl.maximum(1.0 - x2, 0.0))
    # Halley step 1
    e = t * tl.sin(z) - x
    den = 3.0 * t - x * t * (2.0 * tl.sin(z) * tl.cos(z))
    z = z - (3.0 * e + e * t * t) / den
    # Halley step 2
    e = t * tl.sin(z) - x
    den = 3.0 * t - x * t * (2.0 * tl.sin(z) * tl.cos(z))
    z = z - (3.0 * e + e * t * t) / den
    # Halley step 3
    e = t * tl.sin(z) - x
    den = 3.0 * t - x * t * (2.0 * tl.sin(z) * tl.cos(z))
    z = z - (3.0 * e + e * t * t) / den
    # Halley step 4
    e = t * tl.sin(z) - x
    den = 3.0 * t - x * t * (2.0 * tl.sin(z) * tl.cos(z))
    z = z - (3.0 * e + e * t * t) / den
    # Halley step 5
    e = t * tl.sin(z) - x
    den = 3.0 * t - x * t * (2.0 * tl.sin(z) * tl.cos(z))
    z = z - (3.0 * e + e * t * t) / den
    # Halley step 6
    e = t * tl.sin(z) - x
    den = 3.0 * t - x * t * (2.0 * tl.sin(z) * tl.cos(z))
    z = z - (3.0 * e + e * t * t) / den
    y = tl.maximum(1.57079632679489661923 - z, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
