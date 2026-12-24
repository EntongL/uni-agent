import torch
import torch.nn as nn
import triton
import triton.language as tl


# tanh via exp2, stable bounded form (safe for any |x|, no exp overflow).
@triton.jit
def _tanh_exp2(x):
    # tanh(x) = 1 - 2^(1 - 2x*log2e)
    return 1.0 - 2.0 * tl.exp2((1.0 - 2.0 * x) * 1.4426950408889634)


# Softmax over the tiny channel axis C; rows are (b,h,w).
# 1D block offs in [0, RT*CT): row = offs//CT, col = offs%CT.
# Only [RT] 1D intermediates + a single [RT,1] row broadcast (no mixed 2D broadcast).
# Fixed grid of 256 programs, each strides over its row-tiles via tl.num_programs(0).
@triton.jit
def _tanh_softmax_kernel(
    X,
    Y,
    B, H, W,
    C: tl.constexpr,
    RT: tl.constexpr,
    CT: tl.constexpr,
    LOG2E: tl.constexpr,
):
    offs = tl.arange(0, RT * CT)
    r = offs // CT
    c = offs % CT
    c_mask = c < C

    nprog = tl.num_programs(0)
    r0 = tl.program_id(0) * RT

    for _ in range(0, B * H * W // (nprog * RT)):
        rlin = r0 + r
        w = rlin % W
        bh = rlin // W
        h = bh % H
        b = bh // H

        base = ((b * H + h) * W + w) * C + c
        xt = tl.load(X + base, mask=c_mask, other=0.0)
        xt = _tanh_exp2(xt)

        m = tl.max(tl.where(c_mask, xt, float('-inf')), 1)  # [RT]
        e = tl.exp2((xt - m[:, None]) * LOG2E)
        e = tl.where(c_mask, e, 0.0)
        den = tl.sum(e, 1)                                   # [RT]
        out = e / den[:, None]

        tl.store(Y + base, out, mask=c_mask)
        r0 += nprog * RT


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
        CT = _next_pow2(max(C, 4))
        RT = 16
        nprog = 256
        while rows % (nprog * RT) != 0:
            nprog = max(nprog // 2, 1)
        _tanh_softmax_kernel[(nprog,)](x, y, B, H, W, C=C, RT=RT, CT=CT, LOG2E=LOG2E)
        return y
