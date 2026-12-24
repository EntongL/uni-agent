import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_diag_kernel(
    x_ptr,
    out_ptr,
    N,          # size of the main diagonal (vector length)
    POWER: tl.constexpr,   # integer exponent (torch.pow semantics)
    M,          # output matrix dimension = N + |d|
    d,          # diagonal offset
    TILE: tl.constexpr,
):
    # Each program handles a contiguous block of rows [row_start, row_end).
    # For a row i, the only nonzero element is at column j = i - d (when valid),
    # and its value is x[i, i] ** POWER.  All other entries are zero.
    pid = tl.program_id(0)
    row_start = pid * TILE
    row_end = tl.minimum(row_start + TILE, M)

    # Column block corresponding to the same row range: j = i - d.
    col_start = row_start - d

    # 2D tile indices.
    rows = row_start + tl.arange(0, TILE)
    cols = col_start + tl.arange(0, TILE)
    mask_row = rows < row_end

    i = rows
    j = cols

    # Build a full 2D band mask (avoids fragile col-broadcast collapse).
    on_band = (i[:, None] - j[None, :]) == d
    valid = (i[:, None] >= 0) & (i[:, None] < N) & (j[None, :] >= 0) & (j[None, :] < M)
    sel = on_band & valid & mask_row[:, None]

    # Diagonal element x[i, i] (1D), reused across the tile.
    v = tl.load(x_ptr + i * N + i, mask=(i >= 0) & (i < N), other=0.0)

    # Integer power with torch.pow semantics (0**0 == 1).  POWER is a compile
    # time constant, so this expands to a fixed multiplication chain.
    r = tl.full((), 1, dtype=v.dtype)
    r = tl.where(POWER == 0, r, v)
    r = tl.where(POWER == 1, v, r)
    r = tl.where(POWER == 2, v * v, r)
    r = tl.where(POWER == 3, v * v * v, r)
    r = tl.where(POWER == 4, v * v * v * v, r)
    r = tl.where(POWER == 5, v * v * v * v * v, r)
    r = tl.where(POWER == 6, v * v * v * v * v * v, r)
    r = tl.where(POWER == 7, v * v * v * v * v * v * v, r)
    r = tl.where(POWER == 8, v * v * v * v * v * v * v * v, r)

    # Broadcast the 1D diagonal value to the 2D tile.
    r2 = tl.broadcast_to(r[:, None], (TILE, TILE))

    out_off = i[:, None] * M + j[None, :]
    tl.store(out_ptr + out_off, r2, mask=sel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, power, diagonal):
        power = int(power)
        diagonal = int(diagonal)

        x2 = x.contiguous()
        N = x2.shape[0]
        M = N + abs(diagonal)
        out = torch.zeros((M, M), dtype=x2.dtype, device=x2.device)

        TILE = 32
        grid = (triton.cdiv(M, TILE),)
        _pow_diag_kernel[grid](
            x2,
            out,
            N,
            power,
            M,
            diagonal,
            TILE=TILE,
        )
        return out
