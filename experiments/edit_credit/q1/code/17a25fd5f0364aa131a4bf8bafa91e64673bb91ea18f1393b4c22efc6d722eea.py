import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_expm1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    r = tl.maximum(x, 0.0)
    res = tl.exp(r) - 1.0
    tl.store(Y + offs, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_expm1_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(16, 10)]


def get_init_inputs():
    return [get_inputs()[0][1]]
