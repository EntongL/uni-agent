import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x2 = x * x

    # GELU tanh approximation (standard coefficients). arg = 0.7978845608028654
    # * x2 * (1 + 0.044715 * x2); y = 0.5*x2*(1 + tanh(arg)).
    # tanh via base-2 exp with a SMALL intermediate: tanh(arg) = 1 - 2/(1 + exp2(2*arg)).
    # exp2(2*arg) saturates cleanly to 0 (tanh -> -1) at |arg| > ~5, no fp32
    # overflow; avoids the large-magnitude exp of the raw sigmoid form.
    a = 0.7978845608028654
    b = 0.044715
    arg = a * x2 * (1.0 + b * x2)
    u = 1.4426950408889634 * arg  # = 2*arg / ln(2)
    t = 1.0 - 2.0 / (1.0 + tl.exp2(u))
    y = 0.5 * x2 * (1.0 + t)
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
