import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     C, N, L,
                     BLOCK_C: tl.constexpr):
    # X: [B, C, N, L] contiguous, row stride for a fixed (b,n,l) element is N*L.
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] )
    e = tl.program_id(0)  # output element index in [0, B*N*L)
    NL = N * L
    b = e // NL
    rem = e % NL
    n = rem // L
    l = rem % L

    base = b * C * NL + n * L + l
    offs_c = tl.arange(0, BLOCK_C)

    m = tl.full((), float('-inf'), dtype=X.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        vals = tl.load(X + base + (c0 + offs_c) * NL)
        m = tl.maximum(m, tl.max(vals, 0))

    m = tl.maximum(m, 1e-30)
    y = tl.log2(m)
    tl.store(OUT + e, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, L = x.shape
        out = torch.empty((B, 1, N, L), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * N * L,)
        _max_log2_kernel[grid](x, out, C, N, L, BLOCK_C=BLOCK_C)
        return out
