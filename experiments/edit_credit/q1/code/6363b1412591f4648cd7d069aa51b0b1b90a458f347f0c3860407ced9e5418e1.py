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

    # Work in float32 for a stable prefix sum and softmax, then cast back to
    # the tensor's native dtype at store time so we match the reference
    # (torch.cumsum + nn.Softmax) precision in either fp32 or fp16.
    vals32 = vals.to(tl.float32)
    zero32 = tl.zeros((), dtype=tl.float32)

    # Left-to-right inclusive prefix sum: cs[i] = sum_{j<=i} vals[j].
    acc = zero32
    cs = tl.zeros_like(vals32)
    for i in range(0, BLOCK_SIZE):
        col = tl.sum(tl.where(offs == i, vals32, zero32), axis=0)
        acc = acc + col
        cs = tl.where(offs == i, acc, cs)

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
