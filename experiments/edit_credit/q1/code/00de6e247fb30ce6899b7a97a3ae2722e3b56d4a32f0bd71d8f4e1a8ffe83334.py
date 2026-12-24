import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tsign(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _sign_dot_kernel(Xp, Wp, OUTp, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask, other=0.0)
    w = tl.load(Wp + offs, mask=mask, other=0.0)
    ws = _tsign(w)
    prod = x * ws
    s = tl.sum(prod)
    tl.store(OUTp, s)


@triton.jit
def _add_bias_kernel(BP, SCALp, OUTp, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    b = tl.load(BP + offs, mask=mask, other=0.0)
    bs = _tsign(b)
    sc = tl.load(SCALp)
    r = bs + sc
    tl.store(OUTp + offs, r, mask=mask)


def _next_pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.register_parameter("weight", nn.Parameter(torch.randn(input_size, requires_grad=True)))
        self.register_parameter("bias", nn.Parameter(torch.randn(input_size, requires_grad=True)))

    def forward(self, x):
        N = x.numel()
        dev = x.device
        x = x.reshape(-1)
        scal = torch.empty((), device=dev, dtype=x.dtype)
        out = torch.empty_like(x)
        BLOCK = _next_pow2(N)
        _sign_dot_kernel[(1,)](x, self.weight.reshape(-1), scal, N, BLOCK_SIZE=BLOCK)
        _add_bias_kernel[(1,)](self.bias.reshape(-1), scal, out, N, BLOCK_SIZE=BLOCK)
        return out
