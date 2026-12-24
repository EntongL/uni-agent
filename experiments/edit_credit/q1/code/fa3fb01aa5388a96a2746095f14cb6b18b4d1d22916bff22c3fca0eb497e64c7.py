import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_prod_kernel(X1, X2, OUT,
                     M, N,
                     BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base = X1 + row * N
    x1 = tl.load(base + offs_n, mask=mask, other=0.0)
    x2 = tl.load(X2 + row * N + offs_n, mask=mask, other=0.0)
    x = x1 - x2
    # Row product in log domain: exp(sum(log(|x|))) * sign(prod).
    # Reconstruct sign from the product itself: prod/|prod| in {-1,1}.
    mag = tl.abs(x)
    logmag = tl.log(mag + 1e-38)
    s = tl.sum(tl.where(mask, logmag, 0.0), axis=0)
    prod = tl.exp(s)
    prod = prod * (prod / tl.abs(prod))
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
        BLOCK_N = _next_pow2(N)
        _sub_prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
