import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # GELU (tanh approximation, matches PyTorch F.gelu default)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    result = 0.5 * x * (1.0 + tl.math.tanh(inner))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_gelu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
