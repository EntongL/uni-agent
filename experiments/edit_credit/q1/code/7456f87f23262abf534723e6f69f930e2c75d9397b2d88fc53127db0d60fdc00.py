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
    s = x * x  # pow(x, 2)
    # tanh-GELU: 0.5*s*(1 + tanh(sqrt(2/pi)*(s + 0.044715*s^3)))
    inner = tl.sqrt(2.0 / 3.141592653589793) * (s + 0.044715 * s * s * s)
    # tanh via erf: tanh(z) = erf(z/sqrt(2))
    tanh_val = tl.erf(inner / tl.sqrt(2.0))
    out = 0.5 * s * (1.0 + tanh_val)
    tl.store(Y + offs, out, mask=mask)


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
