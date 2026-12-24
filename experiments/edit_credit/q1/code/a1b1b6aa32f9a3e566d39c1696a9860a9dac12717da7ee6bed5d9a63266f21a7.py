import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, B, Out, N, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # bias index: ((row // H) % H) * W + (row % W)
    row = offs // W
    h = (row // H) % H
    w = row % W
    bias_idx = h * W + w
    x = tl.load(X + offs, mask=mask)
    b = tl.load(B + bias_idx, mask=mask)
    out = tl.cos(x) + b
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
        _cos_bias_kernel[grid](x, self.bias[0], out, N, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
