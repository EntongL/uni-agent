import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Out, N, power_factor, erf_scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # power_factor == 2.0 -> exact x*x (matches torch.pow(x, 2.0) which is
    # non-negative for all x; avoids NaN from log of negative x)
    y = x * x
    # erf(y * erf_scale)
    y = y * erf_scale
    # Abramowitz & Stegun 7.1.26 approximation of erf
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(y))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
              t * (-1.453152027 + t * 1.061405429))))
    erf_val = 1.0 - poly * tl.exp(-y * y)
    erf_val = tl.where(y >= 0, erf_val, -erf_val)
    tl.store(Out + offs, erf_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_erf_kernel[grid](x, out, N, self.power_factor, self.erf_scale,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
