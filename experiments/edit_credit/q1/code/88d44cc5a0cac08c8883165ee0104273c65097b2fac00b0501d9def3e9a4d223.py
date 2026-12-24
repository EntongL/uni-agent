import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_scalar_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + tl.zeros([BLOCK_SIZE], tl.int32), mask=mask)
    res = tl.minimum(x, y)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_scalar_kernel[grid](x, self.min_values, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
