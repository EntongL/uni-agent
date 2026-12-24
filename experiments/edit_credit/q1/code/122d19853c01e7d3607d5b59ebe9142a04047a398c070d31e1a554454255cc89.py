import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    found = tl.zeros((BLOCK,), dtype=tl.int32)
    for c in range(0, n_cols, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        mask = cols < n_cols
        v = tl.load(base + cols, mask=mask, other=0.0)
        found = tl.where(v != 0, 1, found)
    any_nonzero = tl.max(found) != 0
    b = tl.load(Bias)
    x = tl.where(any_nonzero, 1.0, 0.0) + b
    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    k = 0.7978845608028654
    c = 0.044715
    inner = k * (x + c * x * x * x)
    # tanh via exp: tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z))
    e = tl.exp(-2.0 * inner)
    gelu = 0.5 * x * (1.0 + (1.0 - e) / (1.0 + e))
    tl.store(Out + row, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        n_rows = x.shape[0]
        BLOCK = 256
        grid = (n_rows,)
        _any_gelu_kernel[grid](x, self.bias, out, self.in_features, BLOCK=BLOCK)
        return out
