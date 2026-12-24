import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minimum_tanh_kernel(a_ptr, x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(a, x)
    y = tl.exp(y)
    y_neg = tl.exp(-y)
    result = (y - y_neg) / (y + y_neg)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape_a, shape_b):
        super().__init__()
        self.param_a = nn.Parameter(torch.randn(shape_a))
        self.param_b = nn.Parameter(torch.randn(shape_b))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _minimum_tanh_kernel[grid](
            self.param_a, x, out, n_elements, BLOCK=BLOCK,
        )
        return out
