import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused per-column std over dim0 (reduction dim). Each program owns one
# column c, loads the whole column in tiles, accumulates sum and sum-of-sq,
# then emits sqrt of the (un)biased variance.
# ---------------------------------------------------------------------------
@triton.jit
def _std_col(
    X,                       # [R, C] contiguous
    STD,                     # [C]
    R,                       # reduction size (rows)
    C,                       # cols
    DEN,                     # denom (unbiased -> R-1, else R)
    EPS,
    BLOCK_R: tl.constexpr,
):
    c = tl.program_id(0)
    base = X + c
    s = tl.zeros((BLOCK_R,), dtype=X.dtype.element_ty)
    ss = tl.zeros((BLOCK_R,), dtype=X.dtype.element_ty)
    r0 = tl.arange(0, BLOCK_R)
    for r in tl.range(0, R, BLOCK_R):
        offs = r + r0
        mask = offs < R
        vals = tl.load(base + offs * C, mask=mask, other=0.0)
        s += vals
        ss += vals * vals
    cnt = R.to(X.dtype.element_ty)
    sumx = tl.sum(s)
    sumsq = tl.sum(ss)
    # biased var  = (sumsq - sumx^2 / n) / n
    # unbiased    = n/(n-1) * biased
    mean2 = (sumsq - (sumx * sumx) / cnt) / cnt
    var = mean2 * (cnt / DEN)
    sd = tl.sqrt(tl.maximum(var, EPS))
    tl.store(STD + c, sd)


# ---------------------------------------------------------------------------
# Final divide: out[i, j] = x[i, j] / std[j]
# ---------------------------------------------------------------------------
@triton.jit
def _div_out(
    X,                       # [R, C] contiguous
    STD,                     # [C]
    OUT,                     # [R, C]
    R,
    C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    r0 = pi * BLOCK_R + tl.arange(0, BLOCK_R)
    c0 = pj * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (r0[:, None] < R) & (c0[None, :] < C)
    xptr = X + r0[:, None] * C + c0[None, :]
    xv = tl.load(xptr, mask=mask, other=0.0)
    sv = tl.load(STD + c0[None, :], mask=c0[None, :] < C, other=1.0)
    res = xv / sv
    optr = OUT + r0[:, None] * C + c0[None, :]
    tl.store(optr, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        dtype = x.dtype
        R, C = x.shape
        DEN = (R - 1) if self.unbiased else R
        std = torch.empty((C,), device=x.device, dtype=dtype)
        out = torch.empty((R, C), device=x.device, dtype=dtype)

        BR = 64
        _std_col[(C,)](x, std, R, C, DEN, 1e-12, BLOCK_R=BR)

        BC = 64
        BRt = 64
        grid = (triton.cdiv(R, BRt), triton.cdiv(C, BC))
        _div_out[grid](x, std, out, R, C, BLOCK_R=BRt, BLOCK_C=BC)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, True]
