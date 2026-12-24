import torch
import torch.nn as nn
import triton
import triton.language as tl


# tanh via exp2 with a stable bounded formulation (works over the full tanh range,
# avoids the exp overflow that a naive tanh would hit for |x| > ~30).
@triton.jit
def _tanh_exp2(x):
    # t = tanh(x) = 1 - 2 / (1 + exp(2x)) = 1 - 2^(1 - 2x*log2e)
    return 1.0 - 2.0 * tl.exp2((1.0 - 2.0 * x) * 1.4426950408889634)


# Row-block softmax kernel: dim C is tiny (e.g. 3). Each program handles RB rows
# (b,h,w) and loops over the C axis in tiles of C_T. exp2 base-e trick for softmax.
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

    offs_rc = tl.arange(0, RB * C_T)
    r = offs_rc // C_T
    c = offs_rc % C_T
    c_mask = c < C

    # Decompose linear row index into (b, h, w).
    rlin = r0 + r
    w = rlin % W
    bh = rlin // W
    h = bh % H
    b = bh // H

    base = X + ((b * H + h) * W + w) * C

    # Pass 1: tanh + max over the (masked) C axis.
    x = tl.load(base + c, mask=c_mask, other=float('-inf'))
    xt = _tanh_exp2(x)
    xm = tl.where(c_mask, xt, float('-inf'))
    m = tl.max(xm, 1)  # [RB]

    # Pass 2: exp(xt - m) over C.
    e = tl.exp2((xt - m[:, None]) * LOG2E)
    e = tl.where(c_mask, e, 0.0)
    den = tl.sum(e, 1)  # [RB]

    out = e / den[:, None]
    tl.store(Y + ((b * H + h) * W + w) * C + c, out, mask=c_mask)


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
        C_T = _next_pow2(C)
        RB = 8
        rows_per_program = (rows + RB - 1) // RB
        grid = (triton.cdiv(rows, RB),)
        _tanh_softmax_kernel[grid](x, y, B, H, W, C=C, RB=RB, C_T=C_T, LOG2E=LOG2E)
        return y
