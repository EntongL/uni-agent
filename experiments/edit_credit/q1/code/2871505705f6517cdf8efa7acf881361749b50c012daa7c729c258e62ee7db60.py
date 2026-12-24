import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x > 0, x, 0.01 * x)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _logsumexp_kernel(X, Out, C, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    x = tl.load(X + row * C + offs, mask=mask, other=float('-inf'))
    xf = x.to(tl.float32)
    m = tl.max(xf, axis=0)
    e = tl.exp(xf - m)
    s = tl.sum(e, axis=0)
    res = (m + tl.log(s)).to(Out.dtype.element_ty)
    tl.store(Out + row, res)


def _cdiv(a, b):
    return (a + b - 1) // b


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()
        self.num_layers = num_layers
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        r = x.shape[0]
        c = x.shape[1]
        n = r * c
        BLOCK1 = 1024
        grid1 = (_cdiv(n, BLOCK1),)
        buf1 = torch.empty((r, c), device=x.device, dtype=x.dtype)
        _leaky_relu_kernel[grid1](x, buf1, n, BLOCK=BLOCK1)
        buf2 = torch.empty((r, c), device=x.device, dtype=x.dtype)
        _leaky_relu_kernel[grid1](buf1, buf2, n, BLOCK=BLOCK1)
        out = torch.empty((r, 1), device=x.device, dtype=x.dtype)
        _logsumexp_kernel[(r,)](buf2, out, c, BLOCK=_next_pow2(c))
        return out
