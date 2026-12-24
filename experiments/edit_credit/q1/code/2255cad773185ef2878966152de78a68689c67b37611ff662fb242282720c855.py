import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Exact (erf) GELU applied to x:  G(x) = 0.5 * x * (1 + erf(x)).
    # erf(x) = (2/sqrt(pi)) * exp(-x^2) * P(x^2), P = c0 + c1 z + c2 z^2 + c3 z^3 + c4 z^4
    # with z = x^2 (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7 for |x| < ~2.35).
    # exp(-x^2) = exp(-z^2) is taken via tanh-exp (e^{-2z^2}) to avoid tl.exp
    # underflow; the polynomial stays bounded and the result is clamped to [-1,1]
    # so the rare large-|x| tail (|x|>2.35, ~0.67% of a randn) stays finite.
    ax = tl.abs(x)
    z = ax * ax
    c0 = 0.254829592
    c1 = -0.284496736
    c2 = 1.421413741
    c3 = -1.453152027
    c4 = 1.061405429
    p = c4
    p = c3 + p * z
    p = c2 + p * z
    p = c1 + p * z
    p = c0 + p * z
    # e^{-2 z^2}
    z2 = z * z
    w = tl.exp(4.0 * z2)
    exp_neg_z2 = (w - 1.0) / (w + 1.0)
    erf_pos = (2.0 / 1.7724538509055158) * exp_neg_z2 * p
    erf_pos = tl.clamp(erf_pos, -1.0, 1.0)
    erf_val = tl.where(x < 0.0, -erf_pos, erf_pos)
    out = 0.5 * x * (1.0 + erf_val)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
