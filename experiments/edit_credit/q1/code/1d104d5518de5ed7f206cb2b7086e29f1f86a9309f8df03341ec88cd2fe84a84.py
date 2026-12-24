import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, B, Y, n_elements, width, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    b = tl.load(B + (offs % width), mask=mask)
    y = tl.cos(x) + b
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])
        self.bias_shape = bias_shape

    def forward(self, x):
        n_elements = x.numel()
        width = self.bias_shape[-1]
        bias_flat = self.bias[0].reshape(-1)
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, bias_flat, out, n_elements, width, BLOCK_SIZE)
        return out
