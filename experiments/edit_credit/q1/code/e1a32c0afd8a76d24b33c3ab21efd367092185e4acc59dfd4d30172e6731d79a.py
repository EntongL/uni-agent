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
    # Transpose b<->s and Lp-normalize along the transposed batch dim (dim 0):
    #   out[s, b, d] = x[b, s, d] / norm(s, d),   norm(s, d) = (sum_b |x[b, s, d]|^P)^(1/P)
    #
    # Each program owns ONE contiguous length-B chunk of x.  A flat linear index
    # idx in [0, B*S*D) maps to b = idx // (S*D), c = idx % (S*D), d = c % D,
    # s = c // D, and the b-dim stride (S*D) is exactly 1 for idx, so the b-run is
    # contiguous: x[b, s, d] = x[idx + (b - b0)*(S*D)].  That run's Lp norm (over
    # b, i.e. dim 0 after the transpose) is computed locally with a single vector
    # reduction -- no cross-program sync, no float64.
    #
    # The chunk is written to out[s, :, d] (a contiguous length-B row of out,
    # address out[s*B + d + b*D]).
    idx = tl.program_id(0)
    b0 = idx // (S * D)
    c = idx - b0 * (S * D)
    d = c % D
    s = c // D

    offs = tl.arange(0, BLOCK)
    bm = offs < B
    xb = tl.load(x_ptr + idx + offs * (S * D), mask=bm, other=0.0)

    if IS_P1:
        acc = tl.sum(tl.abs(xb))
    elif IS_P2:
        acc = tl.sum(xb * xb)
        acc = tl.sqrt(acc)
    else:
        ap = tl.where(xb < 0.0, -xb, xb)
        ap = tl.where(ap == 0.0, 1.0, ap)
        acc = tl.sum(tl.exp(P * tl.log(ap)))
        acc = tl.exp(tl.log(acc) / P)

    norm = tl.where(acc == 0.0, 1.0, acc)
    ov = xb / norm
    tl.store(out_ptr + (s * B + d) + offs * D, ov, mask=bm)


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
        BLOCK = 1
        while BLOCK < B:
            BLOCK *= 2

        _tn_transpose_kernel[(S * D,)](
            x, out, B, S, D, pf,
            BLOCK=BLOCK, IS_P1=IS_P1, IS_P2=IS_P2,
        )
        return out
