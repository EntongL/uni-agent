import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, dim, exponent, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(X + row * n_cols + cols, mask=mask, other=float('-inf'))
    x = tl.math.exp2(x * exponent * 1.4426950408889634)
    x = tl.where(mask, x, 0.0)
    denom = tl.sum(x, axis=0)
    y = x / denom
    tl.store(Out + row * n_cols + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if self.dim == 1:
            n_rows, n_cols = x.shape[0], x.shape[1]
            grid = (n_rows,)
        else:
            n_rows, n_cols = x.shape[1], x.shape[0]
            grid = (n_rows,)
        _pow_softmax_kernel[grid](
            x, out, self.dim, self.exponent, n_rows, n_cols,
            BLOCK=triton.next_power_of_2(n_cols),
        )
        return out
