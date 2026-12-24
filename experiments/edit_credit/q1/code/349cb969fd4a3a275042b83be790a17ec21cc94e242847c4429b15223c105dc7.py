import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Out,
                            N,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # safe fill (0.0, not -inf) so masked max/exp can't collapse to -inf or NaN
    x = tl.load(X + base + offs, mask=mask, other=0.0)

    # LogSoftmax along dim=1
    m = tl.max(x, 0)
    xs = x - m
    expx = tl.where(mask, tl.exp(xs), 0.0)
    s = tl.sum(expx, 0)
    logp = xs - tl.log(s)

    # GELU, erf approximation (matches F.gelu default)
    sqrt2 = 1.4142135623730951
    y = 0.5 * logp * (1.0 + tl.erf(sqrt2 * logp))

    tl.store(Out + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
