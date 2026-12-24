import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(x_ptr, bias_ptr, out_ptr, n_cols, n_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
    any_val = tl.max(tl.abs(x)) > 0
    any_val = tl.minimum(any_val, 1.0)
    b = tl.load(bias_ptr + tl.arange(0, 1))
    v = any_val + b
    # GELU tanh approximation
    c = 0.7978845608028654
    sqrt_2_over_pi = 0.7978845608028654
    inner = c * (v + sqrt_2_over_pi * tl.math.tanh(v * (0.7978845608028654)))
    gelu = 0.5 * v * (1.0 + tl.math.tanh(inner))
    out = gelu
    tl.store(out_ptr + row * 1 + tl.arange(0, 1), out)


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((1,), dtype=torch.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
        acc += tl.max(tl.abs(x))
    any_val = tl.minimum(acc > 0, 1.0)
    b = tl.load(bias_ptr + tl.arange(0, 1))
    v = any_val + b
    gelu = 0.5 * v * (1.0 + tl.math.tanh(0.7978845608028654 * (v + 0.7978845608028654 * tl.math.tanh(v))))
    tl.store(out_ptr + row * 1 + tl.arange(0, 1), gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (x.shape[0],)
        _any_gelu_kernel[grid](x, self.bias, out, self.in_features, BLOCK=BLOCK)
        return out
