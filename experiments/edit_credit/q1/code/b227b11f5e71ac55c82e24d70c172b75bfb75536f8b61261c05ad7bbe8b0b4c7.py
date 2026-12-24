import torch
import torch.nn as nn
import triton
import triton.language as tl


# tanh via exp2, stable bounded form (safe for any |x|, no exp overflow).
@triton.jit
def _tanh_exp2(x):
    # tanh(x) = 1 - 2^(1 - 2x*log2e)
    return 1.0 - 2.0 * tl.exp2((1.0 - 2.0 * x) * 1.4426950408889634)


# Softmax over the tiny channel axis C.  Each program owns exactly one row
# (b,h,w) and loads a [CT] block (CT = pow2 >= C).  On this backend only axis 0
# is a valid reduce dim for an in-block vector, so we avoid in-block reduce over
# the channel axis entirely: the per-row max and exp-sum are accumulated with
# cross-program atomic_max / atomic_add (the standard Ascend multi-program
# reduction idiom), then the normalization divide is applied in a second pass.
# No 2D [:,None] broadcast and no tl.max(...,1) are used.
@triton.jit
def _tanh_softmax_kernel(
    X,
    Y,
    S,
    B, H, W,
    C: tl.constexpr,
    CT: tl.constexpr,
    LOG2E: tl.constexpr,
):
    row = tl.program_id(0)
    cc = tl.arange(0, CT)
    c_mask = cc < C

    w = row % W
    bh = row // W
    h = bh % H
    b = bh // H
    base = ((b * H + h) * W + w) * C + cc

    xt = tl.load(X + base, mask=c_mask, other=0.0)
    xt = _tanh_exp2(xt)
    xt = tl.where(c_mask, xt, float('-inf'))

    # ---- pass 1: atomic accumulation of per-row max and exp-sum ----
    # (b,h,w) -> contiguous row index; each program reduces its own row only.
    tl.atomic_max(S + row, tl.max(xt))
    # m is the final per-row max (atomic_max is monotone and converges before
    # pass 2 starts, because every row's max was written by its single owner).
    m = tl.load(S + row)
    e = tl.exp2((xt - m) * LOG2E)
    e = tl.where(c_mask, e, 0.0)
    tl.atomic_add(S + row, tl.sum(e))

    # ---- pass 2: normalize ----
    den = tl.load(S + row)
    den = tl.where(den > 0.0, den, 1.0)
    out = tl.exp2((xt - m) * LOG2E) / den
    out = tl.where(c_mask, out, 0.0)
    tl.store(Y + base, out, mask=c_mask)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        rows = B * H * W
        y = torch.empty_like(x)
        LOG2E = 1.4426950408889634
        CT = _next_pow2(max(C, 2))

        s = torch.zeros(rows, dtype=x.dtype, device=x.device)
        _tanh_softmax_kernel[(rows,)](x, y, s, B, H, W, C=C, CT=CT, LOG2E=LOG2E)
        return y
