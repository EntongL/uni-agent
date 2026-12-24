import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(x):
    # F.gelu default (approximate='tanh')
    k = 0.7978845608028654
    b = 0.044715
    inner = k * (x + b * x * x * x)
    return 0.5 * x * (1.0 + tl.math.tanh(inner))


@triton.jit
def _any_gelu_kernel(X, Bias, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    anyv = 0.0
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0)
        t = tl.max(tl.where(v != 0.0, 1.0, 0.0), axis=0)
        anyv = tl.maximum(anyv, t)
    b = tl.load(Bias)
    out = _gelu_tanh(anyv + b)
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.bias.shape[0]),
                          device=x.device, dtype=x.dtype)
        N = self.in_features
        BLOCK = 1024
        _any_gelu_kernel[(x.shape[0],)](x, self.bias, out, N, BLOCK=BLOCK)
        return out
