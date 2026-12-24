import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, stride_row, n_cols, exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    ptr = X + row * stride_row + cols
    x = tl.load(ptr, mask=mask, other=float('-inf')).to(tl.float32)
    y = tl.exp(exponent * x)
    denom = tl.sum(y, axis=0)
    out = y / denom
    tl.store(Out + row * stride_row + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1, exponent=2):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        grid = (n_rows,)
        _pow_softmax_kernel[grid](x, out, n_cols, n_cols, self.exponent,
                                  BLOCK=triton.next_power_of_2(n_cols))
        return out
