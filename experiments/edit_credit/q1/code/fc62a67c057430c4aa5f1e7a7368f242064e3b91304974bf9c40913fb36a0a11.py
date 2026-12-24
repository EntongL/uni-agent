import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(X, Out, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float("inf"))
    m = tl.min(x, axis=0)
    s = 1.0 / (1.0 + tl.exp(-m))
    tl.store(Out + row, s)


def _next_pow2(n):
    b = 1
    while b < n:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(n_cols)
        _min_sigmoid_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
