import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, M, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    m = tl.load(M + tl.arange(0, 1), mask=offs < 1)
    res = tl.minimum(x, m)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_kernel[grid](x, self.min_values, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
