import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    # y = x^2 (>= 0), then GELU tanh approximation:
    # 0.5*y*(1 + tanh(0.7978845608028654 * (y + 0.044715 * y^3)))
    y = x * x
    inner = y + 0.044715 * y * y * y
    z = 0.7978845608028654 * inner
    # tanh(z) via exp (z >= 0 here, so e^{2z} never overflows in fp32):
    # (e^{2z}-1)/(e^{2z}+1)
    e2z = tl.exp(2.0 * z)
    tanh_z = (e2z - 1.0) / (e2z + 1.0)
    gelu = 0.5 * y * (1.0 + tanh_z)
    tl.store(out_ptr + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
