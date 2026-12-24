import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(X, W, B, OUT,
                           eps,
                           N: tl.constexpr,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0)
    x64 = x.to(tl.float64)
    mean = tl.sum(x64, axis=0) / N
    xc = tl.where(mask, x64 - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = tl.rsqrt(var + eps).to(tl.float32)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    y = (x - mean.to(tl.float32)) * rstd * w + b

    # per-row product: split sign / magnitude, accumulate log-magnitude in fp64.
    # N (128) is even and values are never exactly zero, so the sign of the
    # product is determined by the parity of the count of negative entries.
    neg = tl.where(mask, tl.where(y < 0, 1.0, 0.0), 0.0)
    negcnt = tl.sum(neg, axis=0)
    sgn = tl.where(tl.math.floor_mod(negcnt, 2.0) > 0, -1.0, 1.0)
    lm = tl.log(tl.where(mask, tl.abs(y) + 1e-38, 1.0)).to(tl.float64)
    logprod = tl.sum(lm, axis=0)
    prod = tl.exp(logprod).to(tl.float32)
    val = prod * sgn.to(tl.float32)
    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            n = normalized_shape[-1]
        else:
            n = normalized_shape
        self.register_parameter("weight", nn.Parameter(torch.ones(n)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(n)))
        self.eps = 1e-5
        self.n = int(n)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.n
        out = torch.empty(B, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_prod_kernel[(B,)](
            x, self.weight, self.bias, out,
            self.eps,
            N=N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
