import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_gelu_kernel(x_ptr, bias_ptr, out_ptr, n_elements, input_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    col = offs % input_size
    b = tl.load(bias_ptr + col, mask=mask)
    y = x + b
    # GELU tanh approximation
    out = 0.5 * y * (1.0 + tl.math.tanh(0.7978845608028654 * (y + 0.044715 * y * y * y)))
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _add_gelu_kernel[grid](
            x, self.bias, out, n_elements, self.input_size, BLOCK=BLOCK,
        )
        return out
