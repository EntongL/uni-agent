import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     B, C, N, L,
                     BLOCK_C: tl.constexpr,
                     BLOCK_L: tl.constexpr):
    # X: [B, C, N, L] contiguous, NL = N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] )
    # One program handles one (b,n): a [BLOCK_C, BLOCK_L] 2D tile, C reduced
    # with a 1D tl.max(axis=1).  Loop over (b,n) with tl.num_programs(0).
    NL = N * L
    nbn = B * N
    nbn_tiles = tl.cdiv(nbn, 1)          # one (b,n) per program
    nl_tiles = tl.cdiv(L, BLOCK_L)
    tiles = nbn_tiles * nl_tiles

    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid < tiles:
        nl = pid % nl_tiles
        bn = pid // nl_tiles             # flat (b,n) index

        b = bn // N
        n = bn % N
        base = b * NL + n * L            # element address of l=0 for this (b,n)

        offs_c = tl.arange(0, BLOCK_C)
        offs_l = nl * BLOCK_L + tl.arange(0, BLOCK_L)

        # 2D tile [BLOCK_C, BLOCK_L]
        tile2d = offs_c[:, None] * NL + offs_l[None, :]

        acc = tl.full((BLOCK_L,), float('-inf'), dtype=X.dtype.element_ty)
        for c0 in tl.range(0, C, BLOCK_C):
            v = tl.load(X + base + c0 * NL + tile2d)
            acc = tl.maximum(acc, tl.max(v, 0))

        acc = tl.maximum(acc, 1e-30)
        tl.store(OUT + base + offs_l, tl.log2(acc))

        pid += nprog


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, L = x.shape
        out = torch.empty((B, 1, N, L), device=x.device, dtype=x.dtype)

        BLOCK_L = triton.next_power_of_2(L)
        BLOCK_C = 16
        grid = (256,)
        _max_log2_kernel[grid](x, out, B, C, N, L,
                               BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L)
        return out
