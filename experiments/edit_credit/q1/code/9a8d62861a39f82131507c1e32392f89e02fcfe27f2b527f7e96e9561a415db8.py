import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(x_ptr, out_ptr, n_elements,
                    power_factor, erf_scale,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # y = pow(x, power_factor) = exp(power_factor * log(x))
    # (erf_scale > 0 so argument sign is preserved; x=0 handled as 0)
    log_pf = tl.math.log(power_factor)
    y = tl.math.exp(x * log_pf)
    y = tl.where(x == 0.0, 0.0, y)
    # out = erf(y * erf_scale)
    y = y * erf_scale
    out = tl.math.erf(y)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_erf_kernel[grid](
            x, out, n_elements,
            self.power_factor, self.erf_scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
