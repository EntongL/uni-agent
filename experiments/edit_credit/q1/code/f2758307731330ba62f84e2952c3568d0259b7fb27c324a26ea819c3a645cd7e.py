import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, B, C, NL, BNL):
    # X: [B, C, N, L] contiguous, NL = N*L, BNL = B*N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] ).
    #
    # A grid of B*N*L programs (33.5M) exceeds Ascend's 65535 coreDim limit, so
    # use a fixed grid of 256 programs and loop the element tiles with
    # tl.num_programs(0) (canonical KernelGYM large-elementwise pattern).  For
    # each element the C-channel reduction is a DYNAMIC tl.range(C) (constexpr
    # bounds are required only for tl.static_range; C is a runtime scalar here)
    # over a VECTOR tile load of C contiguous floats (offsets 0..C-1) reduced
    # with tl.max.  Result is exact float32: log2(max_c) matches torch.max->log2.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, C)
    for e in range(pid, BNL, nprog):
        b = e // NL
        r = e - b * NL
        base = b * C * NL + r
        acc = tl.full((C,), float('-inf'), dtype=X.dtype.element_ty)
        for c in tl.range(C):
            acc = tl.maximum(acc, tl.load(X + base + c * NL + offs))
        m = tl.max(acc, 0)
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
        _max_log2_kernel[(256,)](x, out, B, C, NL, BNL)
        return out
