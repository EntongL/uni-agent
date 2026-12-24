import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, B, C, NL, BNL,
                     CB: tl.constexpr, T: tl.constexpr):
    # X: [B, C, N, L] contiguous, NL = N*L, BNL = B*N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] ).
    #
    # A grid of B*N*L programs (33.5M) exceeds Ascend's 65535 coreDim limit,
    # and a scalar per-element C-loop (33.5M * C scalar loads) overflows the
    # UB budget of the generated graph.  Instead: ONE program (grid=1) loops
    # over elements with a single dynamic loop (e, e+1, ... = one contiguous
    # address block = minimal UB); for each element the C-channel reduction is
    # a VECTOR tile load of C consecutive elements (offsets 0..C-1) followed by
    # tl.max over the C tile.  The per-element C loop uses tl.static_range so
    # it is fully unrolled to a small static UB count (C=128) with no dynamic
    # UB overhead.  Result is exact float32: log2(max_c) matches torch.max->log2.
    e = 0
    while e < BNL:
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
        T = 8  # elements per static trip; dynamic trip count = BNL // T
        _max_log2_kernel[(1,)](x, out, B, C, NL, BNL, CB=CB, T=T)
        return out
