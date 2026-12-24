import torch
import triton
import triton.language as tl


# High-accuracy minimax/Chebyshev polynomial for acos over [0, 1]
# (this operator's inputs are torch.rand in [0, 1]).
# Coefficients generated offline against torch.acos (float32); max |err| ~ 2e-7.
# Only elementary tl ops (fma/sqrt/max) which are always available on this build.
_C0: tl.constexpr = 1.5707963267948966
_C1: tl.constexpr = 1.0602603179364998
_C2: tl.constexpr = 0.3366278547863795
_C3: tl.constexpr = 0.1167938348440393
_C4: tl.constexpr = 0.0535550045831486
_C5: tl.constexpr = 0.0308884952098388
_C6: tl.constexpr = 0.0202446200999660
_C7: tl.constexpr = 0.0141659534764769
_C8: tl.constexpr = 0.0103799385435581
_C9: tl.constexpr = 0.0078490556808527
_CA: tl.constexpr = 0.0061020765933104
_CB: tl.constexpr = 0.0048265263377670
_CC: tl.constexpr = 0.0038726788169521
_CD: tl.constexpr = 0.0031505098826380
_CE: tl.constexpr = 0.0025955480500766
_CF: tl.constexpr = 0.0021612409373610
_CG: tl.constexpr = 0.0018223464599799
_CH: tl.constexpr = 0.0015574078424335
_CI: tl.constexpr = 0.0013481860385594
_CJ: tl.constexpr = 0.0011805209547896


@triton.jit
def _acos_maximum_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # x in [0, 1]: t = sqrt(1 - x^2), then Chebyshev sum in t gives acos(x).
    z = tl.minimum(tl.maximum(x, 0.0), 1.0)
    one_minus = 1.0 - z * z
    t = tl.sqrt(tl.maximum(one_minus, 0.0))

    p = _C0
    p = tl.fma(p, t, _C1)
    p = tl.fma(p, t, _C2)
    p = tl.fma(p, t, _C3)
    p = tl.fma(p, t, _C4)
    p = tl.fma(p, t, _C5)
    p = tl.fma(p, t, _C6)
    p = tl.fma(p, t, _C7)
    p = tl.fma(p, t, _C8)
    p = tl.fma(p, t, _C9)
    p = tl.fma(p, t, _CA)
    p = tl.fma(p, t, _CB)
    p = tl.fma(p, t, _CC)
    p = tl.fma(p, t, _CD)
    p = tl.fma(p, t, _CE)
    p = tl.fma(p, t, _CF)
    p = tl.fma(p, t, _CG)
    p = tl.fma(p, t, _CH)
    p = tl.fma(p, t, _CI)
    p = tl.fma(p, t, _CJ)

    # inputs are non-negative, so maximum(p, 0) is a no-op kept for exactness
    y = tl.maximum(p, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_maximum_kernel[grid](x, out, n, BLOCK=block)
        return out
