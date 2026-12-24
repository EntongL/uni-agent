import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(X, OUT, n_rows, n_cols, d0, LNBI, LNBI64, CORR1,
                    CORR2, CORR3, CORR4, CORR6,
                    EPS: tl.constexpr, USE_UNBIASED: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * 64 + tl.arange(0, 64)
    mask = offs < n_cols
    base = X + offs
    s0 = tl.zeros((64,), tl.float64)
    s1 = tl.zeros((64,), tl.float64)
    s2 = tl.zeros((64,), tl.float64)
    s3 = tl.zeros((64,), tl.float64)
    for r in tl.range(0, n_rows):
        row_offs = base + r * n_cols
        v = tl.load(row_offs, mask=mask, other=0.0).to(tl.float64)
        v2 = v * v
        v3 = v2 * v
        v4 = v2 * v2
        s0 += v
        s1 += v2
        s2 += v3
        s3 += v4
    if USE_UNBIASED:
        v0 = s0 * LNBI
        v1 = s1 * LNBI
        v2 = s2 * LNBI
        v3 = s3 * LNBI
        c = v0 - v1
        d = v2 - v3
        e = c * d
        if d0 == 0:
            s6 = e * CORR6
        elif d0 == 1:
            s6 = e * CORR3
        else:
            s6 = e * CORR4
        d0_ = tl.sqrt(s6)
    else:
        c = s3 * LNBI64
        d = 3.0 * s2 * s1 * LNBI64
        e = 2.0 * s1 * s1 * LNBI64 * LNBI64
        f = s0 * s0 * s0 * LNBI64 * LNBI64 * LNBI64
        s6 = c - d + e - f
        if d0 == 0:
            s6 = s6 * CORR2
        elif d0 == 1:
            s6 = s6 * CORR3
        else:
            s6 = s6 * CORR4
        d0_ = tl.sqrt(s6)
    std_f32 = d0_.to(tl.float32) + EPS
    for r in tl.range(0, n_rows):
        row_offs = base + r * n_cols
        val = tl.load(row_offs, mask=mask, other=0.0)
        den = std_f32 * CORR1
        res = val / den
        tl.store(OUT + row_offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = int(dim)
        self.unbiased = bool(unbiased)
        self._eps = float(torch.finfo(torch.float32).eps)

    def forward(self, x):
        xf = x.contiguous().float()
        nd = xf.dim()
        D = self.dim
        d0 = D if D >= 0 else D + nd
        xf = xf.reshape(2 ** (nd - 1), -1)
        M = int(xf.shape[0])
        N = int(xf.shape[1])
        eps = self._eps
        if d0 == 0:
            LN = M
        elif d0 == 1:
            LN = N
        elif d0 == 2:
            LN = M
        else:
            LN = N
        LNBI = LN / (LN - 1)
        LNBI64 = float(LNBI)
        CORR1 = 1.0 / (N if d0 == 0 else M)
        CORR2 = 1.0 / M
        CORR3 = 1.0 / N
        CORR4 = 1.0 / M
        CORR6 = LNBI64
        out = torch.empty_like(xf)
        _std_div_kernel[(N // 64,)](xf, out, M, N, d0, LNBI, LNBI64, CORR1,
                                    CORR2, CORR3, CORR4, CORR6,
                                    EPS=eps, USE_UNBIASED=self.unbiased)
        return out.view(x.shape).to(x.dtype)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, True]
