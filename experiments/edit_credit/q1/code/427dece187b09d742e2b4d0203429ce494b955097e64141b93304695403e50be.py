import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_gelu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < n_elements
    x = tl.load(X + block_offsets, mask=block_mask)
    lr = tl.where(x > 0, x, 0.01 * x)
    half_sqrt_two = tl.full((), math.sqrt(0.5), dtype=lr.dtype.element_ty)
    sqrt_two = tl.full((), math.sqrt(2.0), dtype=lr.dtype.element_ty)
    cdf_arg = lr * half_sqrt_two * (1.0 + sqrt_two * 0.044715 * lr * lr)
    out = lr * (0.5 * (1.0 + tl.math.tanh(cdf_arg)))
    tl.store(OUT + block_offsets, out, mask=block_mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
