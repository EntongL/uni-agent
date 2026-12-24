import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_relu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    y = tl.where(y >= 0, y, tl.zeros((), dtype=x.dtype))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_relu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
