import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, base, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.exp(base * tl.log(x))
    # clamp to valid acos domain
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos via Newton iteration on cos(theta) = x, start at pi/2
    theta = tl.full([BLOCK], 1.5707963267948966, dtype=tl.float32)
    for _ in range(8):
        c = tl.cos(theta)
        s = tl.sin(theta)
        theta = theta + (c - x) / s
    tl.store(out_ptr + offs, theta, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _pow_acos_kernel[grid](
            x, out, n_elements,
            self.power_base,
            BLOCK=BLOCK,
        )
        return out
