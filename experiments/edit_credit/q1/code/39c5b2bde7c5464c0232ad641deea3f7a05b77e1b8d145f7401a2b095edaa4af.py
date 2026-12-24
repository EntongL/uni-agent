import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, B, Y, H, W, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    pid_w = tl.program_id(2)
    offs = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    x = tl.load(X + ((c * H + h) * W + offs), mask=mask)
    b = tl.load(B + (h * W + offs), mask=mask)
    y = tl.cos(x) + b
    tl.store(Y + ((c * H + h) * W + offs), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])
        self.bias_shape = bias_shape

    def forward(self, x):
        B, C, H, W = x.shape
        bias = self.bias[0]
        out = torch.empty_like(x)
        BLOCK_SIZE = 32
        grid = (C, H, triton.cdiv(W, BLOCK_SIZE))
        _cos_bias_kernel[grid](x, bias, out, H, W, BLOCK_SIZE)
        return out
