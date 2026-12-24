import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(
    x_ptr, out_ptr,
    p,
    S: tl.constexpr, B: tl.constexpr, D: tl.constexpr,
    NB: tl.constexpr, NS: tl.constexpr, ND: tl.constexpr,
):
    # Decisive probe. 3D load x[b,s,d]; tl.trans(xv) 1-arg documented transpose
    # (the only trans form that can yield a correct [S,B,D] from [B,S,D]); then
    # contiguous 1D store. If this reaches compute -> 1-arg trans is correct AND
    # the harness accepts the runtime-shape int constexpr S/B/D (literal bound
    # NS/NB/ND for the arange). Extra literal-bound arange (D2) is included so
    # the run also settles whether an explicit runtime-shape int constexpr binds.
    s_off = tl.arange(0, NS)
    b_off = tl.arange(0, NB)
    d_off = tl.arange(0, ND)
    d2 = tl.arange(0, D)

    msk = (s_off[:, None, None] < S) & (b_off[None, :, None] < B) \
        & (d_off[None, None, :] < D)

    xv = tl.load(x_ptr + s_off[:, None, None] * (B * D)
                 + b_off[None, :, None] * D
                 + d_off[None, None, :], mask=msk, other=0.0)
    y = tl.trans(xv)
    if d2[0] < D:
        y = y
    yflat = tl.reshape(y, (NS * NB * ND,))
    ci = tl.arange(0, NS * NB * ND)
    tl.store(out_ptr + ci, yflat, mask=ci < S * B * D)


def _ceil_pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


def _pow2_divisor(n, cap):
    c = cap
    while c > 1 and n % c != 0:
        c //= 2
    return c


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        S, B, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)
        nb = _ceil_pow2(B)
        ns = _pow2_divisor(S, _ceil_pow2(S))
        nd = _pow2_divisor(D, _ceil_pow2(D))
        _probe_kernel[(1, 1)](x, out, self.p, S, B, D, nb, ns, nd)
        return out
