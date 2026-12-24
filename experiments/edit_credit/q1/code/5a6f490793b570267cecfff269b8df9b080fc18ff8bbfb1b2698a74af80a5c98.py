import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(x_ptr, out_ptr, B, S, D, P, IS_P1: tl.constexpr, IS_P2: tl.constexpr, BLOCK: tl.constexpr):
    # out[s, b, d] = x[b, s, d] / norm(s, d);  norm(s, d) = ( sum_{b<B} |x[b, s, d]|^P )^(1/P)
    #
    # One program per (s, d) column, read as a contiguous length-B batch run
    #   x[b0 + t, s, d] = x_ptr[idx + t],   idx = pid * BLOCK + j,   t = j - (idx % (S*D))
    # (b-dim stride S*D is exactly 1 for the flat index).  The Lp reduction is accumulated
    # in a SCALAR float32 (sequential, no float64 cast -- unsupported by the BiSheng target --
    # and no cross-lane reduction), then applied to the whole contiguous vector.  The
    # normalized row out[s, :, d] is written contiguously (stride 1 over b).
    idx = tl.program_id(0) * BLOCK
    c = idx - (idx // (S * D)) * (S * D)
    d = c % D
    s = c // D

    j = tl.arange(0, BLOCK)
    xb = tl.load(x_ptr + idx + j)

    acc = 0.0
    for t in tl.static_range(BLOCK):
        xb_t = tl.sum(tl.where(j == t, xb, 0.0))
        at = tl.abs(xb_t)
        if IS_P1:
            acc = acc + at
        elif IS_P2:
            acc = acc + xb_t * xb_t
        else:
            at = tl.where(at == 0.0, 1.0, at)
            acc = acc + tl.exp(P * tl.log(at))

    if IS_P1:
        norm = acc
    elif IS_P2:
        norm = tl.sqrt(acc)
    else:
        norm = tl.exp(tl.log(acc) / P)
    norm = tl.where(norm == 0.0, 1.0, norm)
    ov = xb / norm

    dbase = s * B + d
    b = (idx // (S * D)) + (j - (idx - c))
    tl.store(out_ptr + (dbase + b * D), ov)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        IS_P1 = (float(self.p) == 1.0)
        IS_P2 = (float(self.p) == 2.0)
        BLOCK = 1
        while BLOCK < B:
            BLOCK *= 2
        _tn_kernel[(S * D,)](x, out, B, S, D, float(self.p), IS_P1=IS_P1, IS_P2=IS_P2, BLOCK=BLOCK)
        return out
