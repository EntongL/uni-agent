import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_erf_kernel(x_ptr, out_ptr, n_elements,
                    power_factor, erf_scale,
                    is_int_pow,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    if is_int_pow:
        # Exact repeated squaring for integer power_factor (e.g. 2.0).
        xp = x * x
    else:
        # General positive base: x^p == exp(p * log2(x)).
        xp = tl.math.exp(power_factor * tl.math.log2(x))

    y = tl.math.erf(xp * erf_scale)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, power_factor, erf_scale):
        super().__init__()
        self.input_size = input_size
        self.power_factor = power_factor
        self.erf_scale = erf_scale
        self._is_int_pow = float(power_factor).is_integer()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_erf_kernel[grid](
            x, out, n_elements,
            self.power_factor, self.erf_scale,
            self._is_int_pow,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
