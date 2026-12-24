import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_expm1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    xr = tl.maximum(x, 0.0)
    res = tl.exp(xr - 1.0) - 1.0
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_expm1_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(16, 10)]


def get_init_inputs():
    return [get_inputs()[0][1]]
