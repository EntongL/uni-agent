import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # Softplus(x) = ln(1+exp(x)), NaN-free, no fp32 overflow (never computes exp(+x) for x>0).
    # tl has no log1p, so split at ln(2):
    #   x >= ln(2): 1+exp(x) in [2, ~4e38], 1+exp(-x) in [1,2] -> ln(1+exp(x)) = x + ln(1+exp(-x))
    #   x <  ln(2): 1+exp(x) in (1,2] -> ln(1+exp(x)) directly (no cancellation)
    sp = tl.where(x >= 0.6931471805599453,
                  x + tl.log(1.0 + tl.exp(-x)),
                  tl.log(1.0 + tl.exp(x)))
    # mish(x) = x * softplus(x)
    mish = x * sp
    # hardsigmoid (PyTorch default slope=2/3, min=0, max=1) applied to mish/2:
    #   clamp( (2/3)*(mish/2) + 1/2, 0, 1 ) = clamp( mish/3 + 0.5, 0, 1 )
    hs = mish * (1.0 / 3.0) + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)

    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
