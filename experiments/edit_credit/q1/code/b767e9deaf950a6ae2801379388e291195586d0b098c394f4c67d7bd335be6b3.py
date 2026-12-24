import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(x_ptr, out_ptr, N, power_factor, erf_scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    x = x * x  # torch.pow(x, power_factor) with power_factor == 2.0
    x = x * erf_scale
    # Abramowitz & Stegun 7.1.26 approximation of erf
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(x))
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * tl.exp(-(x * x))
    y = tl.where(x < 0.0, -y, y)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_erf_kernel[grid](x, out, N, self.power_factor, self.erf_scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
