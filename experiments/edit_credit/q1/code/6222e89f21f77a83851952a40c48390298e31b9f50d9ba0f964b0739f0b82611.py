import torch
import triton
import triton.language as tl


# Column-reduction std-divide: out[r,c] = x[r,c] / std over axis 0 (rows),
# per-column, with unbiased/bias Bessel divisor.  Accumulators are fp64 for
# reduction stability; the final x*invstd is done in the element dtype so it
# matches torch fp32 reference semantics (div fp32, invstd cast fp64->fp32).
@triton.jit
def _std_div_axis0(
    x_ptr,
    y_ptr,
    R, C, Rf, df,
    BRC: tl.constexpr, BCC: tl.constexpr,
):
    rc = tl.program_id(0)
    cc = tl.program_id(1)
    rs = rc * BRC
    cs = cc * BCC
    rows = rs + tl.arange(0, BRC)
    cols = cs + tl.arange(0, BCC)
    base = x_ptr + rows[:, None] * C + cols[None, :]
    rmask = rows[:, None] < R
    cmask = cols[None, :] < C
    m = rmask & cmask
    # pass1: per-column mean
    a = tl.load(base, mask=m, other=0.0).to(tl.float64)
    csum = tl.sum(tl.where(m, a, 0.0), 0)
    mean = csum / Rf
    # pass2: per-column E[(x-mean)^2]
    dd = tl.load(base, mask=m, other=0.0).to(tl.float64) - mean[None, :]
    c2 = tl.sum(tl.where(m, dd * dd, 0.0), 0)
    invstd = (1.0 / tl.sqrt(c2 / df)).to(tl.float32)
    # elementwise divide in element dtype
    xv = tl.load(base, mask=m, other=0.0)
    res = xv * invstd[None, :]
    tl.store(y_ptr + rows[:, None] * C + cols[None, :], res, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        y = torch.empty_like(x)
        Rf = float(R)
        df = float(R - 1) if self.unbiased else float(R)
        _std_div_axis0[(triton.cdiv(R, 16), triton.cdiv(C, 64))](
            x, y, R, C, Rf, df, BRC=16, BCC=64,
        )
        return y
