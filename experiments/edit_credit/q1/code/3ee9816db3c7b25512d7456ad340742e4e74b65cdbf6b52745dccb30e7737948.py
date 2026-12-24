import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     B, C, N, L,
                     BLOCK_BN: tl.constexpr,
                     BLOCK_C: tl.constexpr,
                     BLOCK_L: tl.constexpr):
    # X: [B, C, N, L] contiguous, NL = N*L.  OUT: [B, 1, N, L].
    # out[b, 0, n, l] = log2( max_c x[b, c, n, l] )
    NL = N * L
    nb_tiles = tl.cdiv(B * N, BLOCK_BN)
    nl_tiles = tl.cdiv(L, BLOCK_L)
    tiles = nb_tiles * nl_tiles

    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid < tiles:
        nl = pid % nl_tiles
        nb = pid // nl_tiles

        offs_bn = nb * BLOCK_BN + tl.arange(0, BLOCK_BN)   # flat (b,n) index
        b = offs_bn // N
        n = offs_bn % N
        mask_bn = offs_bn < (B * N)

        offs_c = tl.arange(0, BLOCK_C)
        offs_l = nl * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        mask2d = mask_bn[:, None, None] & mask_l[None, None, :]

        # tile address: [BLOCK_BN, BLOCK_C, BLOCK_L]
        base = (b[:, None, None] * C * NL
                + offs_c[None, :, None] * NL
                + n[:, None, None] * L
                + offs_l[None, None, :])

        acc = tl.full((BLOCK_BN, BLOCK_L), float('-inf'), dtype=X.dtype.element_ty)
        for c0 in tl.range(0, C, BLOCK_C):
            v = tl.load(X + base + c0 * NL, mask=mask2d, other=float('-inf'))
            acc = tl.maximum(acc, tl.max(v, 1))   # reduce over C -> [BLOCK_BN, BLOCK_L]

        acc = tl.maximum(acc, 1e-30)
        y = tl.log2(acc)
        out_off = b[:, None] * NL + n[:, None] * L + offs_l[None, :]
        tl.store(OUT + out_off, y, mask=mask_bn[:, None] & mask_l[None, :])

        pid += nprog


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, N, L = x.shape
        out = torch.empty((B, 1, N, L), device=x.device, dtype=x.dtype)

        BLOCK_L = 128
        BLOCK_C = 16
        BLOCK_BN = 8
        grid = (256,)
        _max_log2_kernel[grid](x, out, B, C, N, L,
                               BLOCK_BN=BLOCK_BN, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L)
        return out
