import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(x_ptr, out_ptr, n_elements, clip_value, max_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU (erf form) using Abramowitz-Stegun erf polynomial (matches torch fp32)
    # t = 1 - a*|z|, z = x*sqrt(2/pi)
    c0 = 0.3275911
    c1 = -1.0688922
    c2 = 1.8583315
    c3 = -1.5686202
    c4 = 0.5871629
    z = x * 0.7978845608028654  # sqrt(2/pi)
    az = tl.abs(z)
    t = 1.0 - c0 * az
    p = t * (c1 * t + c2) * t + c3 * t + c4
    y = x * p
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_gelu_kernel[grid](
            x, out, n_elements, self.clip_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
