import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(z):
    # Abramowitz & Stegun 7.1.26 approximation of erf(z), |err| < 1.5e-7.
    # erf(z) = sign(z) * (1 - (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t) * exp(-z*z))
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
             - 0.284496336) * t + 0.254829592) * t
    return 1.0 - poly * tl.exp(-z * z)


@triton.jit
def _sign_erf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # sign(x) in {-1, 0, 1}; then erf of that value.
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # erf is odd: erf(s) = s * erf(|s|). |s| in {0,1}.
    as = tl.abs(s)
    e = _erf_approx(as)
    y = tl.where(s < 0, -e, e)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_erf_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
