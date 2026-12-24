import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, n_cols, exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(X + row * n_cols + cols, mask=mask, other=float('-inf'))
    x = x * exponent
    p = tl.exp(x)
    p = tl.where(mask, p, 0.0)
    denom = tl.sum(p, axis=0)
    y = p / denom
    tl.store(Out + row * n_cols + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = int(dim)
        self.exponent = float(exponent)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_cols = x.shape[self.dim]
        grid = (x.shape[0],)
        _pow_softmax_kernel[grid](
            x, out, n_cols, self.exponent,
            BLOCK=triton.next_power_of_2(n_cols),
        )
        return out
