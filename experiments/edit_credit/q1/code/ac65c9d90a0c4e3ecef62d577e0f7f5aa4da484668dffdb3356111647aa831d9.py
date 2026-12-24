import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # sign: -1, 0, or 1
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # gelu erf form: 0.5 * s * (1 + erf(s / sqrt(2)))
    # Since s is in {-1, 0, 1}, precompute using the identity:
    # erf(z) = 1 - erfc(z), and for these specific values we can use
    # a rational approximation. But simplest: use the fact that
    # gelu_erf(1) = 0.5*(1+erf(1/sqrt(2))) and gelu_erf(-1) = -gelu_erf(1) * (1-erf(1/sqrt(2)))/(1+erf(1/sqrt(2)))
    # Actually just compute: for s=1, result = 0.5*(1+erf(0.7071))
    # Use Abramowitz-Stegun approximation for erf:
    # erf(z) ~= 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-z*z)
    # where t = 1/(1 + p*z), p = 0.3275911
    # This is accurate to ~1.5e-7 which should be sufficient
    z = s * 0.7071067811865476  # s / sqrt(2)
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(z))
    # polynomial: 1 - ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t * exp(-z*z)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    ez = tl.exp(-z * z)
    poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
    erf_val = (1.0 - poly * ez)
    # erf is odd: erf(-z) = -erf(z), but our approximation already handles sign via t
    # Actually the A-S approximation gives |erf(z)|, need to apply sign
    erf_val = tl.where(s >= 0, erf_val, -erf_val)
    result = 0.5 * s * (1.0 + erf_val)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
