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
    # Upcast to float64 for higher precision intermediate computation
    x64 = x.to(tl.float64)
    # LeakyReLU with default negative_slope=0.01
    lr64 = tl.where(x64 > 0, x64, 0.01 * x64)
    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    INV_SQRT2 = 0.70710678118654752440084436210485
    erf_arg = lr64 * INV_SQRT2
    erf_val = tl.math.erf(erf_arg)
    gelu64 = lr64 * 0.5 * (1.0 + erf_val)
    gelu32 = gelu64.to(tl.float32)
    tl.store(OUT_ptr + offsets, gelu32, mask=mask)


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
