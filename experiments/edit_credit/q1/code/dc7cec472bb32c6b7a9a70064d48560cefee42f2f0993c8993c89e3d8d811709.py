import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, B, C, NL, BNL,
                     C0: tl.constexpr):
    # X: [B, C, N, L] contiguous, NL = N*L, BNL = B*N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] ).
    #
    # A grid of B*N*L programs (33.5M) exceeds Ascend's 65535 coreDim limit, so
    # use a fixed grid of 256 programs and loop the element tiles with
    # tl.num_programs(0) (canonical KernelGYM large-elementwise pattern).  For
    # each element the C-channel reduction is a CONSTEXPR tl.static_range(C0)
    # of scalar loads (C is a runtime value, so tl.arange / a dynamic tl.range
    # are not usable as the reduction axis; a constexpr inner loop keeps the
    # per-element UB static and unrolled).  Values stay float32; log2(max_c)
    # follows torch.max(dim=1) -> torch.log2.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for e in range(pid, BNL, nprog):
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
        _max_log2_kernel[(256,)](x, out, B, C, NL, BNL, C0=C)
        return out
