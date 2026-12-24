import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused GLU(dim=1) + abs + bias-add for a contiguous (N, C, H, W) tensor.
#
#   GLU(dim=1): xg = x[:, :Cg], xe = x[:, Cg:],  Cg = C//2
#   g   = xg * sigmoid(xe)             # (N, Cg, H, W)
#   out = abs(g) + bias[cg]            # bias (Cg,1,1) broadcast over N,H,W
#
# Contiguous source stride facts (row-major (N, C, S) with S = H*W):
#   For a FIXED (n, cg) the whole spatial row is a contiguous window:
#       xg[n,cg,:] = src[ n*(C*S) + cg*S         .. +S )
#       xe[n,cg,:] = src[ n*(C*S) + (cg+Cg)*S    .. +S )
#   so each (n,cg) program streams a length-S vector from two aligned contiguous
#   windows -> coalesced vector load/store, NO per-element index div/mod.
#
# Flat grid of ROWS * SP_TILES programs, row-major over (row, tile):
#   row  = pid // SP_TILES  in [0, N*Cg)   (n = row//Cg, cg = row%Cg)
#   tile = pid %  SP_TILES  in [0, SP_TILES)


@triton.jit
def _glu_abs_bias_rows(
    x_ptr,        # *src contiguous (N, C, S)
    bias_ptr,     # *src (Cg,)
    out_ptr,      # *dst contiguous (N, Cg, S)
    Cg, S,        # logical feature-half and spatial-tail length
    SP_TILES,     # spatial tiles per row == cdiv(S, TILE_S)
    TILE_S: tl.constexpr,
):
    pid = tl.program_id(0)
    row  = pid // SP_TILES            # in [0, N*Cg)
    tile = pid %  SP_TILES            # in [0, SP_TILES)
    cg   = row % Cg                   # feature b in [0, Cg)
    n    = row // Cg                  # batch index

    CS_S = (2 * Cg) * S               # == C*S  (one batch plane holds C*S elems)
    tile0 = tile * TILE_S

    base_g = ((n * CS_S + cg * S) + tile0).to(tl.int64)   # xg window start
    base_e = base_g + (Cg * S)                            # xe window start (aligned)

    col = tl.arange(0, TILE_S)
    smask = (tile0 + col) < S

    xg = tl.load(x_ptr + base_g + col, mask=smask, other=0.0)
    xe = tl.load(x_ptr + base_e + col, mask=smask, other=0.0)

    bval = tl.load(bias_ptr + cg)     # scalar bias for this feature, broadcast

    g = tl.abs(xg * tl.sigmoid(xe)) + bval

    outbase = ((n * Cg + cg) * S + tile0).to(tl.int64)
    tl.store(out_ptr + outbase + col, g, mask=smask)


_TILE_S = 1024                        # spatial tile width per program (power of two)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = int(in_features)

    def forward(self, x):
        x = x.contiguous()
        N = int(x.shape[0])
        C = int(x.shape[1])
        Cg = C // 2
        S = int(x.numel()) // (N * C)       # trailing spatial product H*W*...

        xf = x.reshape(N, C, S)             # contiguous logical (N, C, S)
        bias_b = self.bias.reshape(Cg).contiguous()   # (Cg,) broadcast feature bias

        out = torch.empty((N, Cg, S), device=x.device, dtype=x.dtype)

        ROWS = N * Cg
        TS = _TILE_S
        SP_TILES = (S + TS - 1) // TS       # spatial tiles per row
        grid = (ROWS * SP_TILES,)

        _glu_abs_bias_rows[grid](
            xf, bias_b, out,
            Cg, S, SP_TILES,
            TILE_S=TS,
        )

        # restore reference trailing spatial shape (drop folded S back to x.shape[2:])
        ndim = x.dim()
        if ndim <= 2:
            return out.reshape(N, Cg)
        if ndim == 3:
            return out.reshape(N, Cg, int(x.shape[2]))
        if ndim == 4:
            return out.reshape(N, Cg, int(x.shape[2]), int(x.shape[3]))
        return out.reshape(N, Cg, int(x.shape[2]), int(x.shape[3]), int(x.shape[4]))
