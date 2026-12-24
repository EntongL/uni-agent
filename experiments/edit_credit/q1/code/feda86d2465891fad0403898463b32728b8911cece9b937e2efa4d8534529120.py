import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n, power_base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # Compute pow(x, power_base) = exp(power_base * log(x))
    y = tl.math.exp(power_base * tl.math.log(x))
    # Compute acos(y) via atan2(1 - y^2, y)
    # acos(y) = atan2(sqrt(1 - y^2), y) for y in [-1, 1]
    one_minus_y2 = tl.maximum(1.0 - y * y, 0.0)
    sqrt_part = tl.math.sqrt(one_minus_y2)
    result = tl.math.atan2(sqrt_part, y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (1,)
        _pow_acos_kernel[grid](x, out, n, self.power_base, BLOCK=BLOCK)
        return out
