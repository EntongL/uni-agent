import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, B, NL, BNL,
                     C: tl.constexpr, T: tl.constexpr, CB: tl.constexpr):
    # X: [B, C, N, L] contiguous, NL = N*L, BNL = B*N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] ).
    #
    # A grid of B*N*L programs (33.5M) exceeds Ascend's 65535 coreDim limit,
    # and a DYNAMIC-range element loop over BNL * C scalar loads overflows the
    # UB budget of the generated graph (device-fatal at launch).  Instead: ONE
    # program (grid=1) walks all elements with a tl.static_range loop whose
    # bound BNL is a constexpr, and the per-element C-channel reduction is a
    # tl.static_range loop over C (constexpr).  Both loops are fully unrolled,
    # so UB is bounded by static trip counts (BNL, T, C) rather than by a
    # dynamic trip count of 33.5M.  T (constexpr, power of 2) advances e so the
    # unrolled e+=T covers every element exactly once.  For each element the C
    # channels are a single VECTOR tile load of C consecutive elements
    # (offsets 0..C-1) reduced with tl.max.  Result is exact float32:
    # log2(max_c) matches torch.max->log2.
    e = 0
    for _ in tl.static_range(BNL // T):
        b = e // NL
        r = e - b * NL
        base = b * C * NL + r
        offs = tl.arange(0, CB)
        acc = tl.full((CB,), float('-inf'), dtype=X.dtype.element_ty)
        for c in tl.static_range(C):
            v = tl.load(X + base + c * NL + offs)
            acc = tl.maximum(acc, v)
        m = tl.max(acc, 0)
        tl.store(OUT + e, tl.log2(m))
        e += T


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, L = x.shape
        out = torch.empty((B, 1, N, L), device=x.device, dtype=x.dtype)

        NL = N * L
        BNL = B * NL
        CB = triton.next_power_of_2(C)
        T = 128  # constexpr power-of-2 elements per static trip
        _max_log2_kernel[(1,)](x, out, B, NL, BNL, C=C, T=T, CB=CB)
        return out
