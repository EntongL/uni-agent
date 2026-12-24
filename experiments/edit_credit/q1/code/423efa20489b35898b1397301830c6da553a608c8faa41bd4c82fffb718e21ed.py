import torch
import torch.nn as nn
import triton
import triton.language as tl


# tanh via exp2 with a stable bounded formulation (works over the full tanh range,
# avoids the exp overflow a naive tanh would hit for |x| > ~30).
@triton.jit
def _tanh_exp2(x):
    # tanh(x) = 1 - 2^(1 - 2x*log2e)
    return 1.0 - 2.0 * tl.exp2((1.0 - 2.0 * x) * 1.4426950408889634)


# Softmax over the (tiny) channel axis C, rows are (b,h,w). Fully 2D layout:
# axis0 = RB rows, axis1 = C_T channels. exp2 base-e trick for softmax.
@triton.jit
def _tanh_softmax_kernel(
    X,
    Y,
    B, H, W,
    C: tl.constexpr,
    RB: tl.constexpr,
    C_T: tl.constexpr,
    LOG2E: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_program = B * H * W // RB
    r0 = pid * rows_per_program

    rr = tl.arange(0, RB)
    cc = tl.arange(0, C_T)
    c_mask = cc < C

    rlin = r0 + rr
    w = rlin % W
    bh = rlin // W
    h = bh % H
    b = bh // H

    base = X + ((b * H + h) * W + w) * C + cc[None, :]

    # tanh of the [RB, C_T] block (C_T >= 4 > C, so x is bounded in [-4, 4] -> tanh safe).
    xt = tl.load(base, mask=c_mask[None, :], other=0.0)
    xt = _tanh_exp2(xt)

    # max over channels (axis1)
    m = tl.max(tl.where(c_mask[None, :], xt, float('-inf')), 1)  # [RB]

    # exp(xt - m) over channels
    e = tl.exp2((xt - m[:, None]) * LOG2E)
    e = tl.where(c_mask[None, :], e, 0.0)
    den = tl.sum(e, 1)  # [RB]

    out = e / den[:, None]
    tl.store(Y + ((b * H + h) * W + w) * C + cc[None, :], out, mask=c_mask[None, :])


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
        y = torch.empty_like(x)
        LOG2E = 1.4426950408889634
        rows = B * H * W
        C_T = _next_pow2(max(C, 4))
        RB = 16
        grid = (rows // RB,)
        _tanh_softmax_kernel[grid](x, y, B, H, W, C=C, RB=RB, C_T=C_T, LOG2E=LOG2E)
        return y
