import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, Out,
                            M, N,
                            BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    # Inclusive cumsum along contiguous last dim (N), then softplus.
    # Load tile, use tl.cumsum over the axis.
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    cs = tl.cumsum(x, axis=0)

    # Softplus default: beta=1, threshold=20
    # out = max(x,0) + log1p(exp(-abs(x)))   when |x| < threshold else x
    beta = 1.0
    threshold = 20.0
    bx = beta * cs
    absx = tl.abs(cs)
    # numerically stable softplus
    sp = tl.where(bx < threshold,
                  tl.maximum(cs, 0.0) + tl.log(1.0 + tl.exp(-absx)),
                  cs)
    obase = Out + row * N
    tl.store(obase + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_softplus_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
