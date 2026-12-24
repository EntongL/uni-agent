import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _pow_softmax_kernel(x_ptr, out_ptr, n, exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + row * n + offs, mask=mask, other=0.0)
    p = tl.exp2(x * exponent * _LOG2E)
    m = tl.max(p, axis=0)
    e = p / m
    denom = tl.sum(e, axis=0)
    tl.store(out_ptr + row * n + offs, e / denom, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        n = xc.shape[self.dim]
        rows = xc.numel() // n
        _pow_softmax_kernel[(rows,)](xc, out, n, self.exponent, BLOCK=n)
        return out
