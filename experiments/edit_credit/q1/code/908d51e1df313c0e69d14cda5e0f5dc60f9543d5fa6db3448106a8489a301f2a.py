import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     in_features,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in range(0, in_features, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < in_features
        v = tl.load(base + idx, mask=mask, other=0.0)
        acc = tl.maximum(acc, tl.abs(v))

    any_val = (tl.max(acc, axis=0) > 0.0).to(tl.float32)

    bias_val = tl.load(bias_ptr + 0)
    x = any_val + bias_val

    # GELU (tanh approximation), matching nn.GELU(approximate='tanh')
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    tanh_val = 2.0 / (1.0 + tl.exp(-2.0 * inner)) - 1.0
    y = 0.5 * x * (1.0 + tanh_val)

    tl.store(out_ptr + row, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), device=x.device, dtype=torch.float32)
        grid = (batch_size,)
        _any_gelu_kernel[grid](x, self.bias, out, self.in_features, BLOCK_SIZE=1024)
        return out
