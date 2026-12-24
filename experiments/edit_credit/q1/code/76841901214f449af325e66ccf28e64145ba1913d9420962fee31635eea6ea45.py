import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, n_cols, exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row * n_cols
    x = tl.load(X + base + cols, mask=mask, other=float('-inf')).to(tl.float32)
    y = tl.exp(tl.pow(x, exponent))
    denom = tl.sum(y, axis=0)
    out = y / denom
    tl.store(Out + base + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1, exponent=2):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        x = x.contiguous()
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        grid = (n_rows,)
        _pow_softmax_kernel[grid](x, out, n_cols, self.exponent,
                                  BLOCK=triton.next_power_of_2(n_cols))
        return out
