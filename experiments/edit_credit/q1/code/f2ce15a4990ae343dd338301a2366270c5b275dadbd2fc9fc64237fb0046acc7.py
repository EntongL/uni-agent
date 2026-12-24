import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, N: tl.constexpr):
    row = tl.program_id(0)
    cc = tl.arange(0, N)
    ptr = row * N + cc

    # fp32 difference.  fp32 d64 = f32(x1 - x2) matches torch's own fp32
    # "x1 - x2" elementwise op (and is finite, no double cast).
    d = tl.load(X1 + ptr) - tl.load(X2 + ptr)

    # Row product = sign * exp(sum(log|d|)).  A direct fp32 multiply of ~128
    # randn factors overflows (magnitude ~1e60 > fp32 max), so carry the value
    # as a log-sum and exponentiate once.  All ops are pure fp32 (no float64
    # exp/log, which the BiSheng HIR pipeline rejects) and there is no division.
    neg = tl.sum(tl.where(d < 0, 1, 0), axis=0)
    sign = tl.where((neg % 2) == 0, 1.0, -1.0)

    logsum = tl.sum(tl.log(tl.abs(d)), axis=0)
    val = sign * tl.exp(logsum)
    tl.store(OUT + row, val)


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
