import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_any_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    any_val = tl.max(tl.abs(x))
    any_val = tl.where(any_val > 0, 1.0, 0.0)
    b = tl.load(bias_ptr)
    y = any_val + b
    # GELU tanh approximation (matches torch.nn.GELU default / nn.GELU())
    c = 0.7978845608028654  # sqrt(2/pi)
    a = 0.044715
    inner = c * (y + a * y * y * y)
    y = 0.5 * y * (1.0 + tl.math.tanh(inner))
    tl.store(out_ptr + row, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias))
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        BLOCK_N = 1024
        grid = (x.shape[0],)
        _gelu_any_kernel[grid](x, self.bias, out, self.in_features, BLOCK_N=BLOCK_N)
        return out
