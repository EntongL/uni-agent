import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, n_elements, mod, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (tanh approximation, matching nn.GELU default):
    # inner = 0.7978845608028654 * (x + 0.044715 * x^3)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    tanh_val = tl.math.tanh(inner)
    gelu = 0.5 * x * (1 + tanh_val)
    # IEEE 754 fmod (matches torch.fmod / numpy.fmod for all signs)
    result = libdevice.fmod(gelu, mod)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_fmod_kernel[grid](x, out, n_elements, self.mod, BLOCK_SIZE=BLOCK_SIZE)
        return out
