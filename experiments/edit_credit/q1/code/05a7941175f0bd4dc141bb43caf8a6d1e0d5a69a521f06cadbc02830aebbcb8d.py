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
    vals = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # One-step shifted prefix sum (suspected HW off-by-one alignment):
    # y[i] = sum_{j<i} vals[j], with y[0] = vals[0].
    # Shift identity: cumsum(vals + v0) == [2v0, v0+v1, v0+v1+v2, ...]
    v0 = tl.sum(tl.where(offs == 0, vals, 0.0), axis=0)
    shifted = vals + tl.where(offs == 0, v0, 0.0)
    cs = tl.cumsum(shifted, axis=0)

    # Row-wise softmax (dim=1), max-subtracted for stability.
    cs_max = tl.max(cs, axis=0)
    exp = tl.exp(cs - cs_max)
    denom = tl.sum(exp, axis=0)
    out = exp / denom
    tl.store(OUT + row * S + offs, out.to(vals.dtype), mask=mask)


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
