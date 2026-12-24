import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(
    X, OUT,
    N, M,
    ROW_TILE: tl.constexpr,
    COL_TILE: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid = tl.program_id(0)  # which column-block
    col0 = pid * COL_TILE
    col_off = tl.arange(0, COL_TILE)
    row_off = tl.arange(0, ROW_TILE)

    carry = tl.zeros((COL_TILE,), dtype=X.dtype.element_ty)
    r = 0
    while r < N:
        rmask = (r + row_off) < N
        if EVEN_M:
            ptr = X + (r + row_off)[:, None] * M + (col0 + col_off)[None, :]
            tile = tl.load(ptr, mask=rmask[:, None], other=0.0)
        else:
            mcol = (col0 + col_off) < M
            ptr = X + (r + row_off)[:, None] * M + (col0 + col_off)[None, :]
            tile = tl.load(ptr, mask=rmask[:, None] & mcol[None, :], other=0.0)
        c = tl.cos(tile)
        # inclusive prefix sum along rows (axis 0) within this tile
        inc = tl.cumsum(c, axis=0)
        out_tile = inc + carry[None, :]
        if EVEN_M:
            optr = OUT + (r + row_off)[:, None] * M + (col0 + col_off)[None, :]
            tl.store(optr, out_tile, mask=rmask[:, None])
        else:
            mcol = (col0 + col_off) < M
            optr = OUT + (r + row_off)[:, None] * M + (col0 + col_off)[None, :]
            tl.store(optr, out_tile, mask=rmask[:, None] & mcol[None, :])
        # carry = exclusive sum of this tile = inc of last valid row - last element
        # sum of c over rows in this tile (only valid rows)
        valid = rmask.to(c.dtype.element_ty)
        tile_sum = tl.sum(c * valid[:, None], axis=0)
        carry += tile_sum
        r += ROW_TILE


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = 1
        for d in x.shape[1:]:
            M *= d
        out = torch.empty_like(x)

        ROW_TILE = 32
        COL_TILE = max(1, triton.next_power_of_2(M))
        COL_TILE = min(COL_TILE, 1024)
        ncol_blocks = triton.cdiv(M, COL_TILE)
        grid = (ncol_blocks,)
        _cos_cumsum_kernel[grid](
            x, out, N, M,
            ROW_TILE=ROW_TILE, COL_TILE=COL_TILE,
            EVEN_M=(M == COL_TILE),
        )
        return out
