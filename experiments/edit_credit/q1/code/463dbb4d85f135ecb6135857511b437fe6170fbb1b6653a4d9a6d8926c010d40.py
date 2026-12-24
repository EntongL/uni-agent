import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(X, Y, N, power_factor, erf_scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xp = tl.exp(power_factor * tl.log(x))
    arg = xp * erf_scale
    # Abramowitz & Stegun 7.1.26
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(arg))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * tl.exp(-arg * arg)
    erf = tl.where(arg < 0, -erf, erf)
    tl.store(Y + offs, erf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_erf_kernel[grid](x, y, N, self.power_factor, self.erf_scale, BLOCK_SIZE=BLOCK_SIZE)
        return y
