import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_prod_kernel(X1, X2, OUT, N,
                     BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    d = tl.load(X1 + row * N + offs, mask=mask, other=0.0) \
      - tl.load(X2 + row * N + offs, mask=mask, other=0.0)
    # Row product via exp(sum(log|d|)) times the sign.  This Triton build lacks
    # tl.prod and tl.sign, so compute log|d| and sign(d)=d/|d| directly.
    mag = tl.abs(d)
    safe = tl.where(mag < 1e-38, 1.0, mag)
    s = tl.sum(tl.where(mask, tl.log(safe), 0.0), axis=0)
    sg = tl.sum(tl.where(mask, d / safe, 0.0), axis=0)
    prod = tl.exp(s) * sg
    tl.store(OUT + row, prod)


def _next_pow2(n):
    b = 1
    while b < n:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        _sub_prod_kernel[(M,)](x1, x2, out, N, BLOCK_N=_next_pow2(N))
        return out
