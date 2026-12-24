import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # sign(x) = (x > 0) - (x < 0)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # gelu tanh approximation (matches PyTorch F.gelu default on CUDA)
    # gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # For s in {-1, 0, 1}, s^3 = s
    # sqrt(2/pi) = 0.7978845608028654
    inner = 0.7978845608028654 * (s + 0.044715 * s)
    result = 0.5 * s * (1.0 + tl.math.tanh(inner))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
