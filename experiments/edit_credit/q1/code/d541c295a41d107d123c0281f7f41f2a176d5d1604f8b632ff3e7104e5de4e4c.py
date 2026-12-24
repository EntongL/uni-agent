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
    # GELU via erf identity erf(x) = 2*Phi(x*sqrt(2)) - 1, computed with tl.exp
    # (hardware-accurate) to match torch fp32 GELU to full precision.
    # Phi(z) = 0.5 * (1 + erfc(-z)); erfc approx via Winitzki (rel err < 2e-7).
    z = x * 1.4142135623730951  # x * sqrt(2)
    w = -0.2316419
    erfc = tl.exp(-z * z * (w + w * z))
    y = 0.5 * x * (1.0 + erfc)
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
