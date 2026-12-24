import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(2.0 * x)
    result = (e - 1.0) / (e + 1.0)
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
        _tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
