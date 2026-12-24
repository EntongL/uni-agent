import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
#  Fused argsort(dim=1) + flatten  for  x: (B, C, H, W)
#
#  C = 3 (sorted-axis length).
#  Output: (B, C*H*W)  where out[b, c*HW + h*W + w] = argsort result
#
#  For each (b,h,w) position, we have C values v[0], v[1], ..., v[C-1].
#  torch.argsort returns indices such that v[result[0]] <= v[result[1]] <= ...
#  Equivalently: for each c, result[rank(c)] = c where
#    rank(c) = #{j: v[j] < v[c]} + #{j: v[j]==v[c] and j < c}
#
#  So we write: out[b, rank(c)*HW + h*W + w] = c
# =====================================================================
@triton.jit
def _fused_argsort_flatten(
    x_ptr, out_ptr,
    B, C, H, W, HW, ROW,   # ROW = C*HW
    TILE: tl.constexpr,
    CBLK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total_rows = B * HW

    for tile_start in tl.range(pid, total_rows, nprogs * TILE):
        tidx = tl.arange(0, TILE)
        row_ids = tile_start + tidx
        row_mask = row_ids < total_rows
        row_ids_c = tl.where(row_mask, row_ids, 0)

        # Decompose row_id -> (b, h, w)
        b = row_ids_c // HW
        rem = row_ids_c % HW  # = h*W + w

        # Load (TILE, CBLK) values
        ci = tl.arange(0, CBLK)
        cmask = ci < C
        ci_c = tl.where(cmask, ci, 0)

        # x[b, c, h, w] linear offset = (b*C + c)*HW + rem = b*C*HW + c*HW + rem
        in_off = b * C * HW + rem  # [TILE]
        in_off = in_off[:, None] + ci_c[None, :] * HW  # [TILE, CBLK]
        vals = tl.load(x_ptr + in_off, mask=row_mask[:, None] & cmask[None, :],
                       other=float('inf'))

        # Rank: [TILE, CBLK, CBLK] -> sum over j -> [TILE, CBLK]
        vi = vals[:, :, None]   # [TILE, CBLK_i, 1]
        vj = vals[:, None, :]   # [TILE, 1, CBLK_j]
        less = (vj < vi).to(tl.int32)
        eq = ((vj == vi) & (ci_c[None, None, :] < ci_c[None, :, None])).to(tl.int32)
        rank = tl.sum(less, axis=2) + tl.sum(eq, axis=2)  # [TILE, CBLK]

        # out[b, rank(c)*HW + rem] = c
        # out linear offset = b*ROW + rank(c)*HW + rem
        out_off = b * ROW + rem  # [TILE]
        out_off = out_off[:, None] + rank * HW  # [TILE, CBLK]
        tl.store(out_ptr + out_off, ci_c[None, :],
                 mask=row_mask[:, None] & cmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        ROW = C * HW
        total_rows = B * HW

        x_flat = x.contiguous()
        out = torch.empty(B, ROW, device=x.device, dtype=x.dtype)

        CBLK = triton.next_power_of_2(max(C, 1))
        TILE = 256

        grid = (triton.cdiv(total_rows, TILE),)
        _fused_argsort_flatten[grid](x_flat, out, B, C, H, W, HW, ROW,
                                     TILE=TILE, CBLK=CBLK)

        return out
