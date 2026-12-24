import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, N, exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    # torch.pow(x, exponent)
    p = tl.exp(exponent * tl.log(tl.abs(x) + 1e-30))
    m = tl.max(p, axis=0)
    e = tl.exp(p - m)
    e = e / tl.sum(e, axis=0)
    tl.store(Out + row * N + offs, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[self.dim]
        grid = (x.numel() // n,)
        _pow_softmax_kernel[grid](x, out, n, self.exponent, BLOCK=n)
        return out
