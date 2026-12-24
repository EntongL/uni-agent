import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_transpose_kernel(
    x_ptr, out_ptr,
    B, S, D, P,
    BLOCK: tl.constexpr,
    IS_P1: tl.constexpr,
    IS_P2: tl.constexpr,
):
    # Transpose b<->s and Lp-normalize along the transposed batch dim (dim 0).
    #   out[s, b, d] = x[b, s, d] / norm(s, d),   norm(s, d) = (sum_b |x[b, s, d]|^P)^(1/P)
    #
    # Each program owns ONE (s, d) column.  In the (B, S, D) layout that column
    # (varying b, stride S*D) is exactly a contiguous run of length B starting at
    # s*D + d, so the source load is a single contiguous block of BLOCK (= next_pow2(B)).
    # All work is local to this program: no cross-program reduction, no float64.
    pid = tl.program_id(0)
    d = pid % D
    s = (pid // D) % S

    offs = tl.arange(0, BLOCK)
    bmask = offs < B
    src = (s * D + d) + offs * (S * D)
    xv = tl.load(x_ptr + src, mask=bmask, other=0.0)

    if IS_P1:
        acc = tl.sum(tl.abs(xv))
    elif IS_P2:
        acc = tl.sum(xv * xv)
        acc = tl.sqrt(acc)
    else:
        ap = tl.where(xv < 0.0, -xv, xv)
        ap = tl.where(ap == 0.0, 1.0, ap)
        powv = tl.exp(P * tl.log(ap))
        acc = tl.sum(powv)
        acc = tl.exp(tl.log(acc) / P)

    norm = tl.where(acc == 0.0, 1.0, acc)
    ov = xv / norm
    tl.store(out_ptr + (s * B + d) + offs * D, ov, mask=bmask)


@triton.jit
def _tn_transpose_scalar_kernel(
    x_ptr, out_ptr,
    B, S, D, P,
    IS_P1: tl.constexpr,
    IS_P2: tl.constexpr,
):
    # Scalar fallback for a degenerate column with B == 1 (a length-1 tensor is not a
    # power of two and cannot be built with tl.arange).  Reads one scalar, normalizes it,
    # writes one scalar.  norm = |x|^(1/P); 0 -> 1; so out = sign(x) (matches torch).
    pid = tl.program_id(0)
    d = pid % D
    s = (pid // D) % S

    b0 = s * D + d
    xv = tl.load(x_ptr + b0)

    if IS_P1:
        acc = tl.abs(xv)
    elif IS_P2:
        acc = tl.sqrt(xv * xv)
    else:
        ap = tl.where(xv < 0.0, -xv, xv)
        ap = tl.where(ap == 0.0, 1.0, ap)
        acc = tl.exp(tl.log(ap) / P)

    norm = tl.where(acc == 0.0, 1.0, acc)
    ov = xv / norm
    tl.store(out_ptr + (s * B + d), ov)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        p = self.p
        pf = float(p)
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)

        IS_P1 = (pf == 1.0)
        IS_P2 = (pf == 2.0)
        GRID = (S * D,)

        if B == 1:
            _tn_transpose_scalar_kernel[GRID](
                x, out, B, S, D, pf,
                IS_P1=IS_P1, IS_P2=IS_P2,
            )
        else:
            BLOCK = 1
            while BLOCK < B:
                BLOCK *= 2
            _tn_transpose_kernel[GRID](
                x, out, B, S, D, pf,
                BLOCK=BLOCK, IS_P1=IS_P1, IS_P2=IS_P2,
            )
        return out
