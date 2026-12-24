import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, min_values_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    m = tl.load(min_values_ptr + 0)
    result = tl.minimum(x, m)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _min_kernel[grid](x, self.min_values, out, n_elements, BLOCK=BLOCK)
        return out
