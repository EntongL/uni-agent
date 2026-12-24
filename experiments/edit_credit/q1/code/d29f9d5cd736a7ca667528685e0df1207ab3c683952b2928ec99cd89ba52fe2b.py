import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_gelu_kernel(X, OUT, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # LeakyReLU with negative_slope=0.01
    lr = tl.where(x >= 0, x, 0.01 * x)
    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Compute in float64 for accuracy to meet tight rtol
    lr64 = lr.to(tl.float64)
    inv_sqrt2 = 0.70710678118654752440
    erf_val = tl.math.erf(lr64 * inv_sqrt2)
    gelu64 = 0.5 * lr64 * (1.0 + erf_val)
    gelu = gelu64.to(tl.float32)
    tl.store(OUT + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_gelu_kernel[grid](x_flat, out, n_elements,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
