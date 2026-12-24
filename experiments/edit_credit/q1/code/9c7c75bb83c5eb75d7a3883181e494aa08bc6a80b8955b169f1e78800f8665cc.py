import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elementwise_min_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y, mask=mask)
    res = tl.minimum(x, y)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        y = self.min_values.reshape(1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _elementwise_min_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
