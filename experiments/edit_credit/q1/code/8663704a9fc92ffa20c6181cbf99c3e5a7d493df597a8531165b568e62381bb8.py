import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(x_ptr, out_ptr, n_elements, clip_value, max_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654  # sqrt(2/pi)
    k = 0.044715
    inner = c * (x + k * x * x * x)
    # tanh(inner) = (exp(2*inner) - 1) / (exp(2*inner) + 1)
    e = tl.exp(2.0 * inner)
    tanh_val = (e - 1.0) / (e + 1.0)
    y = 0.5 * x * (1.0 + tanh_val)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_gelu_kernel[grid](
            x, out, n_elements, self.clip_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
