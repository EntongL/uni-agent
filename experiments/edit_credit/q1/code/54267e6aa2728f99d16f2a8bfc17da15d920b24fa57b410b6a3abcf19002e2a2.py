import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_mul2_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    e = tl.exp(2.0 * x)
    y = 2.0 * (e - 1.0) / (e + 1.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 4096),)
        _tanh_mul2_kernel[grid](x, out, n, BLOCK=4096)
        return out
