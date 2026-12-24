import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_diag_kernel(
    x_ptr,
    out_ptr,
    N,          # input matrix side length
    M,          # output matrix side length (N + |d|), square
    d,          # diagonal offset
    POWER: tl.constexpr,   # integer exponent (torch.pow semantics)
    TILE: tl.constexpr,
):
    # x is the (already pow'd) diagonal matrix.  out is an M x M zero matrix.
    # Fill the band i - j == d with out[i, j] = x[i, j] ** POWER.
    # (For d == 0 this is exactly torch.pow(x, power) on the diagonal.)
    pid = tl.program_id(0)
    row_start = pid * TILE
    row_end = tl.minimum(row_start + TILE, M)

    rows = row_start + tl.arange(0, TILE)
    cols = row_start - d + tl.arange(0, TILE)
    mask_row = rows < row_end

    i = rows
    j = cols

    # Band mask (i - j == d) restricted to valid input/output indices.
    on_band = (i[:, None] - j[None, :]) == d
    valid = (i[:, None] >= 0) & (i[:, None] < N) & (j[None, :] >= 0) & (j[None, :] < N)
    sel = on_band & valid & mask_row[:, None]

    # Read x[i, j] on the band; masked so no out-of-bounds access occurs.
    v = tl.load(x_ptr + i[:, None] * N + j[None, :], mask=sel, other=0.0)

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

    out_off = i[:, None] * M + j[None, :]
    tl.store(out_ptr + out_off, r, mask=sel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, power, diagonal):
        power = int(power)
        d = int(diagonal)

        x2 = x.contiguous()
        N = x2.shape[0]
        M = N + abs(d)            # square (N + |d|) x (N + |d|), as torch.diag produces

        out = torch.zeros((M, M), dtype=x2.dtype, device=x2.device)

        TILE = 32
        grid = (triton.cdiv(M, TILE),)
        _pow_diag_kernel[grid](
            x2,
            out,
            N,
            M,
            d,
            power,
            TILE=TILE,
        )
        return out
