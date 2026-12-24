import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, B, C, NL, BNL,
                     C0: tl.constexpr, E: tl.constexpr):
    # X: [B, C, N, L] contiguous, NL = N*L, BNL = B*N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] ).
    #
    # PROBE (diagnostic): fixed 256-program grid; each program does E
    # CONSTEXPR-bounded elements (guaranteed to compile), each with a
    # CONSTEXPR-bounded C-channel scalar reduction (C0).  Purpose: find the
    # Ascend UB launch ceiling by sweeping the grid while holding the
    # per-program UB fixed (E * C0), to determine whether a larger grid is
    # allowed (and how total UB / grid size / per-program UB interact).
    pid = tl.program_id(0)
    e0 = pid * E
    for j in tl.static_range(E):
        e = e0 + j
        b = e // NL
        r = e - b * NL
        base = b * C * NL + r
        m = tl.full((), float('-inf'), dtype=X.dtype.element_ty)
        for c in tl.static_range(C0):
            m = tl.maximum(m, tl.load(X + base + c * NL))
        tl.store(OUT + e, tl.log2(m))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, L = x.shape
        out = torch.empty((B, 1, N, L), device=x.device, dtype=x.dtype)

        NL = N * L
        BNL = B * NL
        _max_log2_kernel[(256,)](x, out, B, C, NL, BNL, C0=C, E=8)
        return out
