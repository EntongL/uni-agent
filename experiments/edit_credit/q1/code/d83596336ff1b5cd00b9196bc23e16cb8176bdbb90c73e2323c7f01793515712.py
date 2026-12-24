import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, OUT,
                           S,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    base = X + row * S
    vals = tl.load(base + offs, mask=mask, other=0.0)

    # Exclusive left-to-right prefix sum via tl.cumsum(inclusive=False).
    cs = tl.cumsum(vals, axis=0, inclusive=False)

    # Row-wise softmax (dim=1), max-subtracted for stability.
    cs_max = tl.max(cs, axis=0)
    exp = tl.exp(cs - cs_max)
    denom = tl.sum(exp, axis=0)
    out = exp / denom
    tl.store(OUT + row * S + offs, out, mask=mask)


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
