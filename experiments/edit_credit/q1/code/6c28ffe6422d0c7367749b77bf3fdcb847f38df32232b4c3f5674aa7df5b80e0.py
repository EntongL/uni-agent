import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    LOG2E = 1.442695040888963407359924681001892137426645954152984
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # tanh(x) = (1 - e^{-2x}) / (1 + e^{-2x}), computed via exp2 for precision
    t = tl.exp2(-2.0 * x * LOG2E)
    x = (1.0 - t) / (1.0 + t)

    # tanh again
    t = tl.exp2(-2.0 * x * LOG2E)
    x = (1.0 - t) / (1.0 + t)

    # hardsigmoid: clamp(0.2*x + 0.5, 0, 1)
    x = 0.2 * x + 0.5
    x = tl.maximum(tl.minimum(x, 1.0), 0.0)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_hardsigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
