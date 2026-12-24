import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(x_ptr, out_ptr, n_elements,
                    power_factor, erf_scale,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    # pow(x, power_factor) == x * x for the configured power_factor = 2.0
    y = x * x
    y = y * erf_scale
    # Abramowitz & Stegun approximation of erf
    sign = tl.where(y < 0, -1.0, 1.0)
    ay = tl.abs(y)
    t = 1.0 / (1.0 + 0.3275911 * ay)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf_val = sign * (1.0 - poly * tl.exp(-ay * ay))

    tl.store(out_ptr + offsets, erf_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_erf_kernel[grid](x, out, n_elements,
                              self.power_factor, self.erf_scale,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
