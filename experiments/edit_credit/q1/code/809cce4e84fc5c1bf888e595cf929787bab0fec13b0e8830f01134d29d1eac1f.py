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
    # y = pow(x, power_factor)
    if power_factor == 2.0:
        y = x * x
    elif power_factor == 1.0:
        y = x
    elif power_factor == 3.0:
        y = x * x * x
    else:
        y = tl.exp2(power_factor * tl.log2(x))
    # result = erf(y * erf_scale)
    z = y * erf_scale
    res = tl.math.erf(z)
    tl.store(out_ptr + offsets, res, mask=mask)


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
