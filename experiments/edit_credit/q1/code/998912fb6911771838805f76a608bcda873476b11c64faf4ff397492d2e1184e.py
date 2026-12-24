import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(
    x_ptr, out_ptr,
    p,
    S: tl.constexpr, B: tl.constexpr, D: tl.constexpr,
    NB: tl.constexpr, NS: tl.constexpr, ND: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    # Literal power-of-two bounds (from x.shape) -> tl.arange always accepted.
    s_base = pid_s * NS
    d_base = pid_d * ND
    s_off = s_base + tl.arange(0, NS)          # [NS]
    b_off = tl.arange(0, NB)                   # [NB]
    d_off = d_base + tl.arange(0, ND)          # [ND]

    msk = (s_off[:, None, None] < S) & (b_off[None, :, None] < B) \
        & (d_off[None, None, :] < D)

    # ---- (1) TRANSPOSE: out[s, b, d] = x[b, s, d] ---------------------------
    xv = tl.load(x_ptr + s_off[:, None, None] * (B * D)
                 + b_off[None, :, None] * D
                 + d_off[None, None, :], mask=msk, other=0.0)
    y = tl.trans(xv, 0, 1)                       # y[s, b, d] = x[b, s, d]

    # ---- (2) NORMALIZE: out[s, b, d] /= Lp norm over b ----------------------
    if p == 1.0:
        n = tl.sum(tl.abs(xv) * msk, 1)          # [NS, ND]
    elif p == 2.0:
        n = tl.sqrt(tl.sum(xv * xv * msk, 1))
    else:
        n = tl.sum(tl.abs(xv) * msk, 1)
    n = tl.where(n == 0.0, 1.0, n)
    yv = (y / n[:, None, :]).to(out_ptr.dtype.element_ty)

    # ---- store out[s, b, d] -------------------------------------------------
    tl.store(out_ptr + s_off[:, None, None] * (B * D)
             + b_off[None, :, None] * D
             + d_off[None, None, :], yv, mask=msk)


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

        grid = (S // ns, D // nd)
        _tn_kernel[grid](x, out, self.p, S, B, D, nb, ns, nd)
        return out
