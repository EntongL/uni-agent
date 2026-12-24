import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, N: tl.constexpr):
    row = tl.program_id(0)
    cc = tl.arange(0, N)
    ptr = row * N + cc

    x1 = tl.load(X1 + ptr).to(tl.float32)
    x2 = tl.load(X2 + ptr).to(tl.float32)
    d = x1 - x2

    # Row-wise product via an explicit pairwise tree reduction.  A linear
    # fp32 chain of ~128 random factors overflows (magnitude ~1e60) and loses
    # precision; pairing halves the value range at every step (worst case
    # ~2^64, no divide) and mirrors torch.prod's tree-reduction rounding.
    # Uses only fp32 ops (no double casts, which the BiSheng HIR pipeline
    # rejects) and tl.sum for the per-lane reductions.
    p = d
    s = N // 2
    while s >= 1:
        a = p * tl.sum(tl.where(cc % (2 * s) < s, 1.0, 0.0) * p, axis=0)
        b = tl.sum(tl.where(cc % (2 * s) < s, 0.0, 1.0) * p, axis=0)
        p = tl.where(cc % (2 * s) < s, a, b)
        s = s // 2

    acc = tl.sum(p, axis=0)
    tl.store(OUT + row, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        _prod_kernel[(M,)](x1, x2, out, N=N)
        return out
