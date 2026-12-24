import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x2 = x * x
    # exact GELU(x2) = x2 * 0.5 * (1 + erf(x2 / sqrt(2)))
    # accurate erf via Abramowitz & Stegun 7.1.26 (x2 >= 0 here)
    a = x2 * 0.7071067811865476
    p = 0.3275911
    t = 1.0 / (1.0 + p * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * tl.exp(-a * a)
    out = x2 * 0.5 * (1.0 + erf)
    tl.store(y_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
