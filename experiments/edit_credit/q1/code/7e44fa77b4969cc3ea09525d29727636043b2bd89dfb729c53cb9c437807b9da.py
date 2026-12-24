import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    softplus = tl.log(1.0 + tl.exp(x))
    tanh_sp = tl.math.tanh(softplus)
    mish = x * tanh_sp
    y = mish / 2.0
    # hardsigmoid: clamp(1/6 * x + 0.5, 0, 1)
    result = tl.maximum(0.0, tl.minimum(1.0, y / 6.0 + 0.5))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(n_elements, BLOCK),)
        _mish_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
