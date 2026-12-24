import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(X, B, Y, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (H * W)
    x = tl.load(X + offs, mask=mask)
    bidx = (offs // W) * W + (offs % W)
    b = tl.load(B + bidx, mask=mask)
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
        H = x.shape[-2]
        W = x.shape[-1]
        bias = self.bias[0].reshape(-1)
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(H * W, BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, bias, out, H, W, BLOCK_SIZE)
        return out
