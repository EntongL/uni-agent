import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    acc = tl.zeros((), dtype=tl.int32)
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        v = tl.load(base + cols, mask=mask, other=0)
        acc |= tl.max(tl.where(v != 0, 1, 0))
    b = tl.load(bias_ptr)
    x = acc.to(tl.float32) + b
    # tanh-approximation GELU, tanh computed from exp (no tl.tanh / tl.erf)
    k = 0.7978845608028654
    inner = k * (x + 0.044715 * x * x * x)
    e = tl.exp(-2.0 * inner)
    tanh_inner = (1.0 - e) / (1.0 + e)
    y = 0.5 * x * (1.0 + tanh_inner)
    tl.store(out_ptr + row, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, C = x.shape
        out = torch.empty(B, 1, dtype=x.dtype, device=x.device)
        _any_gelu_bias_kernel[(B,)](x, self.bias, out, C, BLOCK_SIZE=1024)
        return out
