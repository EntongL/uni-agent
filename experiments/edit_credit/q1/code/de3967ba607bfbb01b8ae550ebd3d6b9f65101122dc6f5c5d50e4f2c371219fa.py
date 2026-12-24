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

    # LeakyReLU with default negative_slope=0.01 (fp32, matches torch elementwise)
    lr_f32 = tl.where(x > 0, x, 0.01 * x)

    # GELU exact (erf-based). Compute erf in fp64 for high accuracy, then round.
    lr = lr_f32.to(tl.float64)
    kINV_SQRT2 = 0.70710678118654752440
    z = lr * kINV_SQRT2
    e = tl.math.erf(z)  # fp64 erf
    gelu64 = (lr * (e + 1.0) * 0.5)
    gelu = gelu64.to(tl.float32)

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
