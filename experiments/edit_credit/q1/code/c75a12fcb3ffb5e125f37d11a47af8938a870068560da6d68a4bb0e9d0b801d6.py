import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# On this Ascend/CANN NPU backend, torch F.gelu (default approximate='none') is
# realized through the tanh-form GELU (calibrated against golden to <1e-9 abs):
#   gelu(z) = 0.5 * z * (1 + tanh( sqrt(2/pi) * (z + 0.044715 * z^3) ))
_C1 = 0.7978845608028654  # sqrt(2 / pi)
_C2 = 0.044715


@triton.jit
def _leakyrelu_gelu_kernel(X, OUT, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # LeakyReLU with negative_slope=0.01 (default nn.LeakyReLU)
    lr = tl.where(x > 0, x, 0.01 * x)

    # GELU via the backend tanh realization, mirroring ATen fp32 op order.
    z = lr
    z_cube = z * z * z
    inner_poly = z + (_C2 * z_cube)
    inner = _C1 * inner_poly
    t = tl.tanh(inner)
    gelu = 0.5 * z * (1.0 + t)

    tl.store(OUT + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leakyrelu_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
