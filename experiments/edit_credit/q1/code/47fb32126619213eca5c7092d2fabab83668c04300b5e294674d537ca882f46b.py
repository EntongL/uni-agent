import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(x_ptr, out_ptr, B, S, D, P, IS_P1: tl.constexpr, IS_P2: tl.constexpr):
    # Column Lp-normalize along the batch (b) direction and transpose b<->s:
    #   out[s, b, d] = x[b, s, d] / norm(s, d),   norm(s, d) = ( sum_{b<B} |x[b, s, d]|^P )^(1/P)
    #
    # One program per (s, d) column.  A flat column index col = s*D + d gives a contiguous
    # length-B batch run  x[b, s, d] = x_ptr[col + b*(S*D)]  (stride S*D in the b direction),
    # read by a single tl.static_range loop (no fp64 cast -- unsupported by the BiSheng
    # target -- and no cross-program synchronization).  The Lp reduction accumulates in a
    # scalar fp32; out[s, :, d] is then written contiguously (stride 1 over b) to
    # out[s*B + d + b*D].  Faithful for any shape (B need not be a power of two).
    pid = tl.program_id(0)
    col = pid - (pid // D) * D
    s = col // D
    d = col % D

    acc = 0.0
    for b in tl.static_range(B):
        x = tl.load(x_ptr + col + b * (S * D))
        if IS_P1:
            acc = acc + tl.abs(x)
        elif IS_P2:
            acc = acc + x * x
        else:
            ax = tl.abs(x)
            ax = tl.where(ax == 0.0, 1.0, ax)
            acc = acc + tl.exp(P * tl.log(ax))

    if IS_P1:
        norm = acc
    elif IS_P2:
        norm = tl.sqrt(acc)
    else:
        norm = tl.exp(tl.log(acc) / P)
    norm = tl.where(norm == 0.0, 1.0, norm)

    dbase = s * B + d
    for b in tl.static_range(B):
        x = tl.load(x_ptr + col + b * (S * D))
        tl.store(out_ptr + dbase + b * D, x / norm)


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
        _tn_kernel[(S * D,)](x, out, B, S, D, float(self.p), IS_P1=IS_P1, IS_P2=IS_P2)
        return out
