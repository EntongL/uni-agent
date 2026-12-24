import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(z):
    # Abramowitz & Stegun 7.1.26, |err| < 1.5e-7 for all real z.
    ax = tl.abs(z)
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496336
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    t = 1.0 / (1.0 + p * ax)
    poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    erf_pos = 1.0 - poly * tl.exp(-ax * ax)
    return tl.where(z >= 0, erf_pos, -erf_pos)


@triton.jit
def _gelu_leaky_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    ev = _erf_approx(x / sqrt2)
    gelu = x * 0.5 * (1.0 + ev)
    # leaky_relu with negative_slope=0.01, via min/max clamp (no boolean select):
    #   y = max(gelu,0) + 0.01 * min(gelu,0)
    pos_part = tl.maximum(gelu, 0.0)
    neg_part = tl.minimum(gelu, 0.0)
    y = pos_part + 0.01 * neg_part
    tl.store(Y + block_offset, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_leaky_relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
