import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
#  Fused argsort(dim=1) + flatten  for  x: (B, C, H, W),  C=3
#
#  For each (b,h,w) position we have 3 values v0, v1, v2.
#  torch.argsort returns 3 indices such that v[result[0]]<=v[result[1]]<=v[result[2]].
#  Equivalently: for each c, result[rank(c)] = c where
#    rank(c) = #{j: v[j] < v[c]} + #{j: v[j]==v[c] and j < c}
#
#  We compute 3 explicit comparison pairs per row, vectorized over TILE rows.
#  Output: out[b, c*HW + h*W + w] = c   (i.e. out[b, ROW-1 flat] for row b)
# =====================================================================
@triton.jit
def _argsort3_flatten(
    x_ptr, out_ptr,
    B, HW, ROW,    # ROW = 3*HW
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total_rows = B * HW

    for tile_start in tl.range(pid, total_rows, nprogs * TILE):
        tidx = tl.arange(0, TILE)
        row_ids = tile_start + tidx
        row_mask = row_ids < total_rows
        row_ids_c = tl.where(row_mask, row_ids, 0)

        b = row_ids_c // HW
        rem = row_ids_c % HW

        # Load 3 values per row: x[b, c, h, w] at linear offset (b*3+c)*HW + rem
        base = row_ids_c * 3 * HW + rem  # [TILE]
        v0 = tl.load(x_ptr + base, mask=row_mask)
        v1 = tl.load(x_ptr + base + HW, mask=row_mask)
        v2 = tl.load(x_ptr + base + 2 * HW, mask=row_mask)

        # Compute stable ranks for each of the 3 elements
        # rank0 = (v1 < v0) + (v2 < v0)
        # rank1 = (v0 < v1) + (v2 < v1) + (v0 == v1)
        # rank2 = (v0 < v2) + (v1 < v2) + (v0 == v2) + (v1 == v2)
        rank0 = ((v1 < v0).to(tl.int32) + (v2 < v0).to(tl.int32))
        rank1 = ((v0 < v1).to(tl.int32) + (v2 < v1).to(tl.int32) + (v0 == v1).to(tl.int32))
        rank2 = ((v0 < v2).to(tl.int32) + (v1 < v2).to(tl.int32) + (v0 == v2).to(tl.int32) + (v1 == v2).to(tl.int32))

        # Output: out[b, rank(c)*HW + rem] = c
        # out linear offset = b*ROW + rank(c)*HW + rem
        out_base = b * ROW + rem  # [TILE]

        # Write c=0 at rank0 position
        tl.store(out_ptr + out_base + rank0 * HW, tl.zeros([TILE], dtype=tl.int32), mask=row_mask)
        # Write c=1 at rank1 position
        ones = tl.full([TILE], 1, dtype=tl.int32)
        tl.store(out_ptr + out_base + rank1 * HW, ones, mask=row_mask)
        # Write c=2 at rank2 position
        twos = tl.full([TILE], 2, dtype=tl.int32)
        tl.store(out_ptr + out_base + rank2 * HW, twos, mask=row_mask)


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

        TILE = 256
        grid = (triton.cdiv(total_rows, TILE),)
        _argsort3_flatten[grid](x_flat, out, B, HW, ROW, TILE=TILE)

        return out
