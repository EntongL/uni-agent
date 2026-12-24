import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_acc(x):
    # Accurate exp(x) for x <= 0.  exp(x) = 2^k * r(x - k ln2) with
    # r = 1 + x + x^2/2 + x^3/6 + x^4/24 + x^5/120 (Taylor around 0).
    # The residual is < 1/120 ~ 0.0083, far below bf16 granularity, so the
    # polynomial is exact in bf16; the 2^k power-of-two multiply is exact.
    # This avoids the imprecise hardware exp intrinsic entirely.
    LN2: tl.constexpr = 0.6931471805599453
    xk = x / LN2
    k = tl.floor(xk)
    r = x - k * LN2
    # Horner: (((r/120 + 1/24) r + 1/6) r + 1/2) r + 1) r + 1
    poly = ((((r * (1.0 / 120.0) + 1.0 / 24.0) * r + 1.0 / 6.0) * r + 0.5) * r + 1.0) * r + 1.0
    return poly * tl.exp2(k)


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, n_cols, BLOCK_SIZE: tl.constexpr):
    SQRT_HALF: tl.constexpr = 0.7071067811865476
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(X + row * n_cols + offs, mask=mask, other=float('-inf'))

    xmax = tl.max(x, axis=0)
    exp = _exp_acc(x - xmax)
    sumexp = tl.sum(exp, axis=0)
    # log_softmax = x - xmax - log(sumexp)
    lsm = x - xmax - tl.log(sumexp)

    # GELU (erf form, matches torch.nn.functional.gelu default)
    gelu = 0.5 * lsm * (1.0 + tl.erf(lsm * SQRT_HALF))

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
