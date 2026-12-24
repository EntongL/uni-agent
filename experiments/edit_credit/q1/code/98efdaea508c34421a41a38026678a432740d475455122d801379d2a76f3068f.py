import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(x_ptr, out_ptr, n, exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + row * n + offs, mask=mask, other=0.0)
    y = tl.exp2(x * exponent * 1.4426950408889634)
    denom = tl.sum(y, axis=0)
    tl.store(out_ptr + row * n + offs, y / denom, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.shape[self.dim]
        rows = x.numel() // n
        grid = (rows,)
        _pow_softmax_kernel[grid](x, out, n, self.exponent, BLOCK=n)
        return out
