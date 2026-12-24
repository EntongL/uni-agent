import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_matmul_kernel(X, W, B, OUT, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    one = tl.full((), 1.0, w.dtype)
    negone = tl.full((), -1.0, w.dtype)
    zero = tl.full((), 0.0, w.dtype)
    sw = tl.where(w > 0, one, tl.where(w < 0, negone, zero))
    sb = tl.where(b > 0, one, tl.where(b < 0, negone, zero))
    dot = tl.sum(x * sw, 0)
    out = dot + sb
    tl.store(OUT + offs, out, mask=mask)


def _next_pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )
        self.input_size = input_size

    def forward(self, x):
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = x.numel()
        out = torch.empty_like(bias)
        BLOCK_SIZE = _next_pow2(N)
        _sign_matmul_kernel[(1,)](x, weight, bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
