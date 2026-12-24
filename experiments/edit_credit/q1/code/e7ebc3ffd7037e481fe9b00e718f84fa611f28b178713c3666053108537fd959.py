import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_broadcast_kernel(X, M, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    m = tl.load(M, mask=offs[0] < 1)
    y = tl.minimum(x, m)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        m = self.min_values.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_broadcast_kernel[grid](x, m, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
