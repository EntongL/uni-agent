import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Reference computes: hardsigmoid( tanh( tanh(x) ) ).
    # tanh is applied TWICE, then hardsigmoid = clamp(0.2*t + 0.5, 0, 1).
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1), computed with tl.exp for accuracy.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # ---- first tanh ----
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)

    # ---- second tanh ----
    e = tl.exp(2.0 * t)
    t = (e - 1.0) / (e + 1.0)

    # hardsigmoid: clamp(0.2*t + 0.5, 0, 1)
    t = 0.2 * t + 0.5
    t = tl.maximum(tl.minimum(t, 1.0), 0.0)
    tl.store(Y + offs, t, mask=mask)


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
