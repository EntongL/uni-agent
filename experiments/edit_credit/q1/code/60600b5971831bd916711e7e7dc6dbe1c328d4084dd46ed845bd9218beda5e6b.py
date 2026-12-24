import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    NEG_INF = float("-inf")
    x = tl.load(X + row * N + offs, mask=mask, other=NEG_INF)
    # cumulative sum along the row (inclusive). Masked lanes carry -inf pad but
    # trailing pad does not affect inclusive prefix values of valid lanes.
    cs = tl.cumsum(x, 0)
    # softmax along the row; zero out padded lanes so they do not enter the sum
    valid = tl.where(mask, cs, NEG_INF)
    m = tl.max(valid, 0)
    e = tl.exp(valid - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    res = e / s
    tl.store(Out + row * N + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
