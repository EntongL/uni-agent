import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * x
    # GELU (default tanh)
    SQRT2_OVER_SQRTPI: tl.constexpr = 0.7978845608028654
    c: tl.constexpr = 0.044715
    inner = SQRT2_OVER_SQRTPI * (y + c * y * y * y)
    t = tl.exp(2.0 * inner)  # tanh(x) = (e^{2x}-1)/(e^{2x}+1)
    tanh_val = (t - 1.0) / (t + 1.0)
    res = 0.5 * y * (1.0 + tanh_val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
