import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for c in range(0, n_cols, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        mask = cols < n_cols
        v = tl.load(base + cols, mask=mask)
        acc = acc | v
    # any over dim=1 -> boolean scalar (1.0 if any nonzero)
    b = tl.load(Bias)
    x = tl.where(acc != 0, 1.0, 0.0) + b
    # GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c0 = 0.7978845608028654
    c1 = 0.044715
    h = c0 * (x + c1 * x * x * x)
    t = tl.exp(-2.0 * h)
    gelu = 0.5 * x * (1.0 - t / (1.0 + t))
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
