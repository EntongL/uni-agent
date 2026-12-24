import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out,
                     in_features,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * in_features
    acc = 0.0
    for start in range(0, in_features, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < in_features
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += tl.sum((x != 0.0).to(tl.float32), axis=0)
    any_val = tl.minimum(acc, 1.0)
    b = tl.load(Bias)
    v = any_val + b
    # GELU tanh approximation (matches torch.nn.GELU default)
    v = 0.5 * v * (1.0 + tl.math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
    tl.store(Out + row, v)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty((batch, 1), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        _any_gelu_kernel[(batch,)](
            x, self.bias, out,
            self.in_features,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
