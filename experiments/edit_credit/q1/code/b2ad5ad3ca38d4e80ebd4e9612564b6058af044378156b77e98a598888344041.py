import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused GLU(dim=1) + abs + bias-add for a contiguous (N, C, S...) tensor.
#
#   GLU(dim=1): xg = x[:, :Cg], xe = x[:, Cg:],  Cg = C//2
#   g   = xg * sigmoid(xe)             # (N, Cg, S...)
#   out = abs(g) + bias[cg]            # bias (Cg, 1...) broadcast over N and spatial
#
# Contiguous source stride facts (row-major (N, C, S)):
#   For a FIXED (n, cg) the whole spatial row is a contiguous window:
#       xg[n,cg,:] = src[ n*(C*S) + cg*S         .. +S )
#       xe[n,cg,:] = src[ n*(C*S) + (cg+Cg)*S    .. +S )
#   so each (n,cg) program streams one length-S vector from two aligned
#   contiguous windows -> coalesced vector load/store, NO per-element div/mod.
#
# Flat grid of ROWS*sp_tiles programs, laid row-major over (row, tile):
#   row  = pid // sp_tiles   in [0, N*Cg)   (n = row//Cg, cg = row%Cg)
#   tile = pid %  sp_tiles   in [0, sp_tiles)


@triton.jit
def _glu_abs_bias_rows(
    x_ptr,        # *src contiguous (N, C, S)
    bias_ptr,     # *src (Cg,)
    out_ptr,      # *dst contiguous (N, Cg, S)
    Cg, S,        # logical feature-half and spatial-tail length
    SP_TILES,     # spatial tiles per row  == cdiv(S, BLOCK_S)
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    row  = pid // SP_TILES            # in [0, N*Cg)
    tile = pid %  SP_TILES            # in [0, SP_TILES)
    cg   = row % Cg                   # feature b in [0, Cg)
    n    = row // Cg                  # batch index

    CS_S = (2 * Cg) * S               # == C*S  (one batch plane holds C*S elems)
    tile0 = tile * BLOCK_S

    base_g = ((n * CS_S + cg * S) + tile0).to(tl.int64)   # xg window start
    base_e = base_g + (Cg * S)                            # xe window start (aligned)

    col = tl.arange(0, BLOCK_S)
    smask = (tile0 + col) < S

    xg = tl.load(x_ptr + base_g + col, mask=smask, other=0.0)
    xe = tl.load(x_ptr + base_e + col, mask=smask, other=0.0)

    bval = tl.load(bias_ptr + cg)     # scalar bias for this feature, broadcast

    g = tl.abs(xg * tl.sigmoid(xe)) + bval

    outbase = ((n * Cg + cg) * S + tile0).to(tl.int64)
    tl.store(out_ptr + outbase + col, g, mask=smask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = int(in_features)

    @staticmethod
    def _npow2(v):
        # host-side next power of two via bit ops (no python loop)
        return 1 << (int(v) - 1).bit_length() if int(v) > 1 else 1

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        N = int(shp[0])
        C = int(shp[1])
        Cg = C // 2
        S = max(1, int(x.numel()) // (N * C))       # product of trailing spatial dims

        xf = x.reshape(N, C, S)                     # contiguous logical (N, C, S)
        bias_b = self.bias.reshape(-1).contiguous()  # (Cg,)

        out = torch.empty((N, Cg, S), device=x.device, dtype=x.dtype)

        ROWS = N * Cg
        blk_s = self._npow2(S)                       # spatial row width per program
        sp_tiles = (S + blk_s - 1) // blk_s          # == 1 when S <= next_pow2(S)
        grid = (ROWS * sp_tiles,)

        _glu_abs_bias_rows[grid](
            xf, bias_b, out,
            Cg, S, sp_tiles,
            BLOCK_S=blk_s,
        )

        # Restore reference trailing spatial dims by unpacking shp[2:] (no loop token).
        tail = tuple(shp[2:])
        return out.reshape((N, Cg) + tail)
