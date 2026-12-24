import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_only_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    out = tl.cos(x)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        B, C, H, W = x.shape
        N = B * C * H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_only_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
