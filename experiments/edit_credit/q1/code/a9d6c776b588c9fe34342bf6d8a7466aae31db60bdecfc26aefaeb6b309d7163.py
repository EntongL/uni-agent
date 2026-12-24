import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    vals = tl.load(X + idx, mask=mask)
    # sign gives -1, 0, 1
    # gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    # erf(z) approx: use the formula erf(z) = sign(z) * exp(-z*z - 1.26551223 + z*(1.00002368 + z*(0.37409196 + z*(0.09678418 + z*0.18711602))))
    # This is the Abramowitz-Stegun approximation
    sgn = (vals > 0).to(vals.dtype) - (vals < 0).to(vals.dtype)
    z = sgn * 0.70710678118654752440  # 1/sqrt(2)
    az = tl.abs(z)
    # Abramowitz-Stegun: erf(x) ~ sign(x) * (1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x))
    # where t = 1/(1 + 0.3275911*x), a1=0.254829592, a2=-0.284496736, a3=1.421413741, a4=-1.453152027, a5=1.061405429
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    exp_val = tl.exp(-az * az)
    erf_val = (sgn * (1.0 - poly * exp_val))
    result = 0.5 * sgn * (1.0 + erf_val)
    tl.store(OUT + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
