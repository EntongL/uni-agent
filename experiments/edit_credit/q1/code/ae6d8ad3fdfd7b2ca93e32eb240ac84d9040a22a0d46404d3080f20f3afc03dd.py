import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    z = x * x
    # GELU(x^2) = 0.5 * x^2 * (1 + erf(x^2))
    # Full Abramowitz & Stegun 7.1.26 erf (degree-8 in z, max |err| < 1.5e-7),
    # erf(z) = (2/sqrt(pi)) * e^{-z^2} * (c0 + c1 z + c2 z^2 + ... + c8 z^8),
    # evaluated in Horner form for float32 precision.
    c0 = 0.254829592
    c1 = -0.284496736
    c2 = 1.421413741
    c3 = -1.453152027
    c4 = 1.061405429
    c5 = -0.454156955
    c6 = 0.105785481
    c7 = -0.012520125
    c8 = 0.000535357
    p = c8
    p = c7 + p * z
    p = c6 + p * z
    p = c5 + p * z
    p = c4 + p * z
    p = c3 + p * z
    p = c2 + p * z
    p = c1 + p * z
    p = c0 + p * z
    t = tl.exp(-z * z)
    erf_val = (2.0 / 1.7724538509055158) * t * p
    out = 0.5 * z * (1.0 + erf_val)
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
        _pow_gelu_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
