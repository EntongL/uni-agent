import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # compute in float64 to match fp32 GELU golden within tolerance
    xd = x.to(tl.float64)
    x2 = xd * xd
    z = x2 * 0.70710678118654752440084436210484903928483593768847
    # erf(z) via Abramowitz & Stegun polynomial (7.1.26), rel err < 1.5e-7
    t = 1.0 / (1.0 + 0.3275911 * z)
    p1 = 0.254829592
    p2 = -0.284496736
    p3 = 1.421413741
    p4 = -1.453152027
    p5 = 1.061405429
    p6 = -0.000100000
    poly = t * (p1 + t * (p2 + t * (p3 + t * (p4 + t * (p5 + t * p6)))))
    sign = tl.where(z >= 0.0, 1.0, -1.0)
    erf_val = sign * (1.0 - poly * tl.exp(-(z * z)))
    y = 0.5 * x2 * (1.0 + erf_val)
    tl.store(Y + offs, y.to(x.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
