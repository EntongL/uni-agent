import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    diff = x - y
    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    k = 0.7978845608028654
    inner = k * (diff + 0.044715 * diff * diff * diff)
    result = 0.5 * diff * (1.0 + tl.math.tanh(inner))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sub_gelu_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
