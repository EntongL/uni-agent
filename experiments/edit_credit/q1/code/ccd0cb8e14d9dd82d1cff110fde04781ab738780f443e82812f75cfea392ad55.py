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

    zero = tl.zeros((), dtype=X.dtype.element_ty)
    carry = tl.zeros((COL_TILE,), dtype=X.dtype.element_ty) + zero
    r = 0
    while r < N:
        rmask = (r + row_off) < N
        ptr = X + (r + row_off)[:, None] * M + (col0 + col_off)[None, :]
        if EVEN_M:
            tile = tl.load(ptr, mask=rmask[:, None], other=0.0)
        else:
            mcol = (col0 + col_off) < M
            tile = tl.load(ptr, mask=rmask[:, None] & mcol[None, :], other=0.0)
        c = tl.cos(tile)
        inc = tl.cumsum(c, axis=0)
        out_tile = inc + carry[None, :]
        optr = OUT + (r + row_off)[:, None] * M + (col0 + col_off)[None, :]
        if EVEN_M:
            tl.store(optr, out_tile, mask=rmask[:, None])
        else:
            mcol = (col0 + col_off) < M
            tl.store(optr, out_tile, mask=rmask[:, None] & mcol[None, :])
        tile_sum = tl.sum(tl.where(rmask[:, None], c, 0.0), axis=0)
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
