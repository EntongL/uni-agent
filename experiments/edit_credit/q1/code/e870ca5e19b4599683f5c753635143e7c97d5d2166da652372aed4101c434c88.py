import torch
import triton
import triton.language as tl


# Kernel 1: compute per-tile inclusive prefix (over rows) and per-tile totals.
#   x is 2D [M, N] row-major.  Tile = [BLOCK_M, BLOCK_N].
#   Each program handles one (row-tile, col-tile).
@triton.jit
def _tile_prefix_kernel(X, P, S, M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    tm = tl.program_id(0)
    tn = tl.program_id(1)

    row = tm * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tn * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row < M
    col_mask = col < N
    mask = row_mask[:, None] & col_mask[None, :]

    ptr = X + row[:, None] * N + col[None, :]
    v = tl.load(ptr, mask=mask, other=0.0)
    v = tl.log(v)

    # Inclusive prefix along the row (axis 0) inside the tile.
    inc = tl.cumsum(v, axis=0)
    tl.store(P + row[:, None] * N + col[None, :], inc, mask=mask)

    # Per-column total of the tile.
    tot = tl.sum(v, axis=0)
    tl.store(S + tm * N + col, tot, mask=col_mask)


# Kernel 2: exclusive prefix of the per-tile totals (over row-tiles), one per column.
@triton.jit
def _tile_scan_kernel(S, R, M, N, num_tiles, BLOCK_N: tl.constexpr):
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = col < N

    ptr = S + tl.arange(0, num_tiles) * N + col[None, :]
    s = tl.load(ptr, mask=(tl.arange(0, num_tiles)[:, None] < num_tiles) & col_mask[None, :],
                other=0.0)
    # Exclusive prefix along the tile axis.
    excl = tl.cumsum(s, axis=0) - s
    tl.store(R + tl.arange(0, num_tiles) * N + col[None, :], excl,
             mask=(tl.arange(0, num_tiles)[:, None] < num_tiles) & col_mask[None, :])


# Kernel 3: out[m, c] = P[m, c] + R[tile(m), c]
@triton.jit
def _finalize_kernel(P, R, Out, M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    tm = tl.program_id(0)
    tn = tl.program_id(1)

    row = tm * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tn * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row < M
    col_mask = col < N
    mask = row_mask[:, None] & col_mask[None, :]

    p = tl.load(P + row[:, None] * N + col[None, :], mask=mask, other=0.0)
    r = tl.load(R + tm * N + col, mask=col_mask, other=0.0)
    out = p + r[None, :]
    tl.store(Out + row[:, None] * N + col[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        device = x.device

        BLOCK_M = 64
        BLOCK_N = max(16, triton.next_power_of_2(N))
        num_tiles = triton.cdiv(M, BLOCK_M)

        P = torch.empty_like(x)
        S = torch.empty((num_tiles, N), dtype=x.dtype, device=device)
        R = torch.empty((num_tiles, N), dtype=x.dtype, device=device)

        grid1 = (num_tiles, triton.cdiv(N, BLOCK_N))
        _tile_prefix_kernel[grid1](x, P, S, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        _tile_scan_kernel[(triton.cdiv(N, BLOCK_N),)](S, R, M, N, num_tiles,
                                                      BLOCK_N=BLOCK_N)
        _finalize_kernel[grid1](P, R, out, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
