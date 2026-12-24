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
    # exact GELU (erf form), matches nn.GELU() default 'none'
    sqrt_half = 0.7071067811865475
    # erf via exp approximation: erf(z) ~ 1 - exp(-z^2 - p*z) ... use tanh-equivalent exact
    # Use: 0.5 * x * (1 + erf(x * sqrt(0.5)))
    # compute erf with a stable rational-free approach using tl.math
    e = tl.math.erf(x * sqrt_half)
    gelu = 0.5 * x * (1.0 + e)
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
