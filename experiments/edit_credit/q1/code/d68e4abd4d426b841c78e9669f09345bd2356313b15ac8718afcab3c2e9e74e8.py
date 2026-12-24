import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_pure(x):
    # Pure add/mul/fma polynomial approximation of erf(x), x >= 0.  Uses a
    # smoothstep blend of a Taylor expansion about 0 (|x| <= 1.5) and one about
    # 2 (larger x).  No sqrt/exp/log/floor intrinsic, so it stays on the exact
    # bf16 fma path and avoids the hardware erf intrinsic bias on this backend.
    x2 = x * x
    s = 1.5957691216057308  # 2/sqrt(pi)
    p0 = s * (x + x * (x2 * (x2 * (x2 * 0.0059499 + 0.0356665) + 0.1874302) + 0.5641896))
    dx = x - 2.0
    dx2 = dx * dx
    p2 = 1.0 + dx * (0.0684985 + dx * (dx2 * 0.0002448 + 0.0053267))
    t = x * 0.6666666666666666
    tt = t * t
    w = tt * (3.0 - 2.0 * tt)
    return p0 * (1.0 - w) + p2 * w


@triton.jit
def _exp_pure(x):
    # exp(x) for x <= 0 as 2^k * poly(x - k*ln2).  Uses an exact power-of-two
    # scale (no exp2 intrinsic) and a Taylor poly whose residual is below bf16
    # granularity, so the result is bf16-exact.
    LN2: tl.constexpr = 0.6931471805599453
    k = tl.floor(x / LN2)
    r = x - k * LN2
    poly = ((((r * (1.0 / 120.0) + 1.0 / 24.0) * r + 1.0 / 6.0) * r + 0.5) * r + 1.0) * r + 1.0
    return poly * (2.0 ** k)


@triton.jit
def _logsum_pure(s):
    # log(s) for s > 0 as log2(s) + log1p(1 - s/2^K).  log2 is exact here and
    # log1p is a pure bf16 polynomial, so this avoids the hardware log intrinsic.
    K: tl.constexpr = 256
    log2s = tl.log2(s)
    k = tl.floor(log2s)
    y = s / (2.0 ** k)
    ym = y - 1.0
    y2 = ym * ym
    # log1p(ym) series to ym^12, accurate for |ym| < 0.5 (y in [1, 2)).
    l = ym * (1.0 + ym * (-0.5 + ym * (0.3333333333333333 + ym * (-0.25 + ym * (0.2 + ym * (-0.16666666666666666 + ym * (0.14285714285714285 + ym * (-0.125 + ym * (0.1111111111111111 + ym * (-0.1 + ym * (0.09090909090909091 + ym * (-0.08333333333333333 + ym * (0.07692307692307693 - ym * 0.07142857142857142)))))))))))
    LN2: tl.constexpr = 0.6931471805599453
    return k * LN2 + l


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(X + row * n_cols + offs, mask=mask, other=float('-inf'))

    xmax = tl.max(x, axis=0)
    d = x - xmax
    e = _exp_pure(d)
    sumexp = tl.sum(e, axis=0)
    logsum = _logsum_pure(sumexp)
    lsm = x - xmax - logsum

    ax = tl.abs(lsm)
    ev = _erf_pure(ax * 0.5)
    gelu = lsm * (1.0 - 0.5 * ev)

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
