import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    # tanh(x) = (e^2x - 1) / (e^2x + 1)
    ex2 = tl.exp(2.0 * x)
    t = (ex2 - 1.0) / (ex2 + 1.0)
    # sigmoid(t) = 1 / (1 + e^-t)
    sig = 1.0 / (1.0 + tl.exp(-t))
    tl.store(Y + offsets, sig, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_SIZE = _next_pow2(max(1, (N + 255) // 256))
        grid = (256,)
        _tanh_sigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    return [torch.randn(16, 3, 64, 64)]


def get_init_inputs():
    return []
