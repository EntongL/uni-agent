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

    # Exact GELU sigmoid form via base-2 exp (exp2 = exp(e*2.302585093 * u)).
    # arg = 0.7978845608028654 * x2 * (1 + 0.044715 * x2);
    # y = 0.5 * x2 * sigmoid(arg) = 0.5*x2 / (1 + exp2(-e*2.302585093*arg)).
    # exp2 is a base-2 transcendental, often more accurate than base-e exp.
    a = 0.7978845608028654
    b = 0.044715
    c = 2.302585093 * 0.7978845608028654  # e * a
    d = 2.302585093 * 0.044715            # e * b
    u = x2 * (c + d * x2)
    y = 0.5 * x2 / (1.0 + tl.exp2(-u))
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
