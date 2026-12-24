import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    # gelu tanh approximation: 0.5 * c * (1 + tanh(sqrt(2/pi) * (c + 0.044715 * c^3)))
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    k = 0.7978845608028654
    a = 0.044715
    z = k * (c + a * c * c * c)
    e = tl.exp(2.0 * z)
    tanh_z = (e - 1.0) / (e + 1.0)
    y = 0.5 * c * (1.0 + tanh_z)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out
