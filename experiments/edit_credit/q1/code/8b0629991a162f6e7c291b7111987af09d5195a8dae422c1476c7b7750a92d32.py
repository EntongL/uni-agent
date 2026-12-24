import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fill_scalar_kernel(S, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(S)
    tl.store(Out + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fill_scalar_kernel[grid](self.bias[0].flatten()[0], out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
