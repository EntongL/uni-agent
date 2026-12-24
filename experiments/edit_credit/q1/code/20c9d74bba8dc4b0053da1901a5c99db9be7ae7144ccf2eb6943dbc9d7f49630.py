import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, Out, S, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    base = X + row * S
    x = tl.load(base + offs, mask=mask)
    # inclusive cumulative sum along the row (dim=1)
    cs = tl.cumsum(x, 0)
    # softmax along the row
    # mask out padded lanes with -inf so they do not contribute
    cs_m = tl.where(mask, cs, float('-inf'))
    m = tl.max(cs_m, 0)
    e = tl.exp(cs_m - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    res = e / s
    obase = Out + row * S
    tl.store(obase + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(S)
        _cumsum_softmax_kernel[(B,)](x, out, S, BLOCK_SIZE=BLOCK_SIZE)
        return out
