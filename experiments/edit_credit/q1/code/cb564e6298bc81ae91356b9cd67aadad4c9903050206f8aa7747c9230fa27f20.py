import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * M + offs, mask=mask, other=0.0)
    # numerically stable logsumexp, avoiding -inf in the reduction
    xmax = tl.max(tl.where(mask, x, float("-inf")), axis=0)
    p = tl.exp2((x - xmax) * 1.4426950408889634)
    s = tl.sum(tl.where(mask, p, 0.0), axis=0)
    lse = xmax + tl.log2(s) * 0.6931471805599453
    lsm = x - lse
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * lsm * (1.0 + tl.erf(lsm * 0.7071067811865476))
    tl.store(OUT + row * M + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().float()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 1
        while BLOCK_SIZE < N:
            BLOCK_SIZE *= 2
        _logsoftmax_gelu_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
