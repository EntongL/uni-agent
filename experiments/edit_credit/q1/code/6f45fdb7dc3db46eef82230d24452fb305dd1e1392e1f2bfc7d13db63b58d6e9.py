import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, B, Y, n_elements, bias_numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Reference: x = torch.cos(x); x += self.bias[0]. The bias (1,H,W) broadcasts
    # over the batch dimension, so its flat index is offs % bias_numel.
    b = tl.load(B + (offs % bias_numel), mask=mask)
    y = tl.cos(x) + b
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape=(1, 32, 32)):
        super().__init__()
        if bias_shape is None:
            shape = (1, 32, 32)
        else:
            shape = tuple(int(s) for s in bias_shape)
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(shape))])

    def forward(self, x):
        bias = self.bias[0].reshape(-1)
        out = torch.empty_like(x)
        n_elements = x.numel()
        bias_numel = bias.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, bias, out, n_elements, bias_numel, BLOCK_SIZE)
        return out
