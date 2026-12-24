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
    # erf(x) = 2/sqrt(pi) * exp(-x^2) * (c0 + c1 x^2 + c2 x^4 + c3 x^6 + c4 x^8)
    t = tl.exp(-(z * z))
    c0 = 0.254829592
    c1 = -0.284496736
    c2 = 1.421413741
    c3 = -1.453152027
    c4 = 1.061405429
    poly = c0 + z * (c1 + z * (c2 + z * (c3 + z * c4)))
    erf_val = (2.0 / 1.7724538509055158) * t * poly
    # erf(-x) = -erf(x); for x>=0 (always here, x=x*x>=0)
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
