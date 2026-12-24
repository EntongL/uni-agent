import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_broadcast_kernel(X, M, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    m = tl.load(M)
    y = tl.minimum(x, m)
    tl.store(Out + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_broadcast_kernel[grid](x, self.min_values, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
