import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_gelu_kernel(X_ptr, OUT_ptr, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # LeakyReLU with negative_slope=0.01
    lr = tl.where(x > 0, x, 0.01 * x)
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Compute in float64 for higher precision to match PyTorch
    lr64 = lr.to(tl.float64)
    SQRT2_64 = 1.41421356237309504880168872420969807856967187537694807317667973799
    arg64 = lr64 / SQRT2_64
    e64 = tl.math.erf(arg64)
    gelu64 = 0.5 * lr64 * (1.0 + e64)
    gelu = gelu64.to(lr.dtype)
    tl.store(OUT_ptr + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
