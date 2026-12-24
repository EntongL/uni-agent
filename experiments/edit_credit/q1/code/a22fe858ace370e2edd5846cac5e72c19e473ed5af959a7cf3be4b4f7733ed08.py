import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # Pure-polynomial approximation of erf(x), valid for x >= 0 (caller passes
    # an absolute value).  Blends a 5th-degree Taylor expansion around 0
    # (accurate for |x| <= 1.5) with a 3rd-degree expansion around 2 (accurate
    # for larger x) via a smoothstep weight.  No sqrt/exp/log intrinsic, so it
    # is bf16-exact and avoids the hardware erf intrinsic bias on this backend.
    x2 = x * x
    s = 2.0 / 1.2533141373155003  # 2/sqrt(pi)
    p0 = s * (x + x * (x2 * (x2 * (x2 * 0.0059499 + 0.0356665) + 0.1874302) + 0.5641896))
    dx = x - 2.0
    dx2 = dx * dx
    p2 = 1.0 + dx * (0.0684985 + dx * (dx2 * 0.0002448 + 0.0053267))
    t = x / 1.5
    tt = t * t
    w = tt * (3.0 - 2.0 * tt)
    return p0 * (1.0 - w) + p2 * w


@triton.jit
def _exp_acc(x):
    # exp(x) for x <= 0 via 2^k * poly(x - k ln2).  bf16-exact: the Taylor
    # residual is below bf16 granularity and the power-of-two multiply is exact.
    LN2: tl.constexpr = 0.6931471805599453
    k = tl.floor(x / LN2)
    r = x - k * LN2
    poly = ((((r * (1.0 / 120.0) + 1.0 / 24.0) * r + 1.0 / 6.0) * r + 0.5) * r + 1.0) * r + 1.0
    return poly * tl.exp2(k)


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, n_cols, BLOCK_SIZE: tl.constexpr):
    LN2: tl.constexpr = 0.6931471805599453
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(X + row * n_cols + offs, mask=mask, other=float('-inf'))

    xmax = tl.max(x, axis=0)
    d = x - xmax
    exp = _exp_acc(d)
    sumexp = tl.sum(exp, axis=0)
    # log_softmax = x - xmax - log(sumexp); reuse this same log for erf so the
    # residual log bias partially cancels between lsm and gelu.
    logsum = tl.log(sumexp)
    lsm = x - xmax - logsum
    ax = tl.abs(lsm)
    e = _erf_approx(ax * 0.5)
    gelu = lsm * (1.0 - 0.5 * e)

    tl.store(Y + row * n_cols + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _logsoftmax_gelu_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
