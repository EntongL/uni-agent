import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, B, C, NL, BNL):
    # X: [B, C, N, L] contiguous, NL = N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] ).
    #
    # Fixed grid of 256 programs; each program loops over output elements
    # (tile over B*N*L, i.e. over B and N*L) and, for each, reduces the
    # channel axis C with a scalar tl.max over scalar tl.load.  A grid above
    # 65535 programs fails on Ascend (invalid coreDim), so we keep the grid
    # constant and push the work into inner loops instead.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # Per-element channel reduction.
    for e in range(pid, BNL, nprog):
        b = e // NL
        r = e - b * NL
        base = b * C * NL + r
        m = tl.full((), float('-inf'), dtype=X.dtype.element_ty)
        for c in range(C):
            m = tl.maximum(m, tl.load(X + base + c * NL))
        m = tl.maximum(m, 1e-30)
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
