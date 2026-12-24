import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(X, OUT, M, N, D0, CORR0, CORR1, CORR2, CORR3, DSCALE,
                    TBLK: tl.constexpr, EPS: tl.constexpr):
    n = tl.program_id(0)
    s0 = tl.full((), 0.0, tl.float32)
    s1 = tl.full((), 0.0, tl.float32)
    s2 = tl.full((), 0.0, tl.float32)
    s3 = tl.full((), 0.0, tl.float32)
    if D0 == 1:
        LN = N
        invLN = 1.0 / N
        invLN1 = 1.0 / (N - 1)
    else:
        LN = M
        invLN = 1.0 / M
        invLN1 = 1.0 / (M - 1)
    for s in tl.range(0, M):
        v = tl.load(X + s * N + n)
        v2 = v * v
        v3 = v2 * v
        s0 += v
        s1 += v2
        s2 += v3
        s3 += v * v3
    v0 = s0 * invLN
    v1 = s1 * invLN
    v2 = s2 * invLN
    v3 = s3 * invLN
    var3 = (v0 - v1) * (v2 - v3)
    if D0 == 0:
        stdc = tl.sqrt(var3 * CORR0)
    elif D0 == 1:
        stdc = tl.sqrt(var3 * CORR1)
    else:
        stdc = tl.sqrt(var3 * CORR2)
    d0 = tl.sqrt(var3)
    s = (d0 + EPS) * DSCALE
    if D0 == 0:
        std = s * CORR2
    elif D0 == 1:
        std = s * CORR3
    else:
        std = s * CORR2
    for s in tl.range(0, M):
        r = tl.load(X + s * N + n)
        tl.store(OUT + s * N + n, r / std)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = int(dim)
        self.unbiased = bool(unbiased)
        self._eps = float(torch.finfo(torch.float32).eps)

    def forward(self, x):
        orig_shape = list(x.shape)
        orig_ndim = x.dim()
        orig_dtype = x.dtype
        xf = x.contiguous().float()
        nd = xf.dim()
        D = self.dim
        d0 = D if D >= 0 else D + nd
        xf = xf.reshape(2 ** (nd - 1), -1)
        M = int(xf.shape[0])
        N = int(xf.shape[1])
        eps = self._eps
        LNc = N if d0 == 1 else M
        CORR0 = 1.0 / LNc
        CORR1 = LNc / (LNc - 1)
        CORR2 = 1.0 / N if d0 == 0 else 1.0 / M
        CORR3 = 1.0 / M if d0 == 1 else 1.0 / N
        TBLK = 32
        DSCALE = 1.0 / float(TBLK)
        out = torch.empty_like(xf)
        _std_div_kernel[(N,)](xf, out, M, N, d0, CORR0, CORR1, CORR2, CORR3, DSCALE,
                              TBLK=TBLK, EPS=eps)
        return out.view(orig_shape).to(orig_dtype)


def get_inputs():
    return [torch.randn(32, 32)]


def get_init_inputs():
    return [1, False]
