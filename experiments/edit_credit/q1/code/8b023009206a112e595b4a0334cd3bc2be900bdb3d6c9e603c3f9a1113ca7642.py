import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x2 = x * x
    # exact GELU exp form (precomputed half-constants, no cancellation):
    # y = x2 / (1 + exp(-arg)), arg = (0.5*a)*x2 + (0.5*b)*x2^2
    a = 0.3989422804014327  # = 0.5 * 0.7978845608028654
    b = 0.0223575          # = 0.5 * 0.044715
    arg = x2 * (a + b * x2)
    y = x2 / (1.0 + tl.exp(-arg))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
