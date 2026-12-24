import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # pow: x ** power_base
    y = tl.exp(power_base * tl.log(x))
    # clamp to [-1, 1]
    z = tl.where(y < -1.0, -1.0, y)
    z = tl.where(z > 1.0, 1.0, z)
    # acos(z) = pi/2 - asin(z); asin(z) = atan2(z, sqrt(1 - z^2))
    # compute asin via atan2 with arctan(1) via double-angle iterations
    zz = tl.where(z < 0.0, -z, z)
    zz = tl.where(zz > 1.0, 1.0, zz)
    r = tl.sqrt(tl.maximum(0.0, 1.0 - zz * zz))
    arctan_x = zz / r
    arctan_y = tl.full([BLOCK_SIZE], 1.0, dtype=tl.float32)
    for _ in range(16):
        m = tl.sqrt(1.0 + arctan_x * arctan_x)
        arctan_x = arctan_x / (1.0 + m)
        arctan_y = arctan_y * m
    asin_z = (1.5707963267948966 - 0.7853981633974483 * arctan_y) * tl.where(z < 0.0, -1.0, 1.0)
    out = 1.5707963267948966 - asin_z
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _pow_acos_kernel[grid](x, out, n_elements, self.power_base, BLOCK_SIZE=BLOCK_SIZE)
        return out
