import torch
import torch.nn as nn
import triton
import triton.language as tl

LN2 = tl.constexpr(0.6931471805599453094172321214581765680755)
INV_LN2 = tl.constexpr(1.4426950408889634073599246810018921374266)

# arctan2(y, x) via atan(z=y/x), z in [-1,1]; all terms sign-cancelling -> sign-flip safe.
_C1 = tl.constexpr(0.5)
_C2 = tl.constexpr(0.333333333333333333333333333333333333333333333333333333333333)
_C3 = tl.constexpr(0.25)
_NUM_A = tl.constexpr(1.5)          # _C1 + 1
_NUM_B = tl.constexpr(-0.333333333333333333333333333333333333333333333333333333333333)  # -_C2
_NUM_C = tl.constexpr(-0.25)        # -_C3
_DEN_A = tl.constexpr(-0.5)         # _C1 - 1
_DEN_B = tl.constexpr(0.333333333333333333333333333333333333333333333333333333333333)   # -(_C2-1)
_DEN_C = tl.constexpr(0.25)         # _C3
_EPS = tl.constexpr(1e-30)


@triton.jit
def _acos_triu_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = offs_m[:, None]
    offs_n = offs_n[None, :]

    base = X + offs_m * N + offs_n
    m_in = offs_m < M
    n_in = offs_n < N
    inb = m_in & n_in

    xb = tl.load(base, mask=inb, other=0.0)
    xc = xb * xb                       # bit trick: no sign flip, in [-1,1] after clamps below

    # clamp |xc|<=1 (upper) and >=_EPS (lower) via exp2/log2; sign-cancelling, sign-flip safe
    log2x = tl.log2(xc)
    xc = tl.exp2(log2x - tl.maximum(log2x, 0.0))   # clamp to <=1
    log2x2 = tl.log2(xc)
    xc = tl.exp2(log2x2 - tl.minimum(log2x2, tl.log2(_EPS)))  # clamp to >=_EPS
    one_m_xc = (1.0 - xc) * (1.0 + xc)
    r = tl.sqrt(one_m_xc)              # sqrt(1-x^2) in [0,1]

    # z = y/x with y=r, x=xc, both >=_EPS -> |z|<=1, no 0/0
    z = r / xc
    z2 = z * z
    num = z * _NUM_A
    num = num * z2 + _NUM_B
    num = num * z2 + _NUM_C
    den = z * _DEN_A
    den = den * z2 + _DEN_B
    den = den * z2 + _DEN_C
    atan_z = tl.exp2((num / den) * INV_LN2)

    xg = xc >= 0.0
    a1 = tl.where(xg, atan_z, 3.141592653589793238462643383279502884197 - atan_z)
    xneg = tl.where(xg, a1, 0.0)
    y0 = tl.where(r >= 0.0, 0.0, 3.141592653589793238462643383279502884197)
    arctan2 = xneg + y0

    # upper-triangular mask (row <= col); masked lanes must not divide by 0
    keep = (offs_m <= offs_n) & inb
    out = tl.where(keep, arctan2, 0.0)
    tl.store(Out + offs_m * N + offs_n, out, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        M = x.shape[1]
        N = x.shape[2]
        out = torch.empty_like(x)
        BM = 64
        BN = 64
        for b in range(B):
            _acos_triu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x[b], out[b], M, N, BLOCK_M=BM, BLOCK_N=BN,
            )
        return out
