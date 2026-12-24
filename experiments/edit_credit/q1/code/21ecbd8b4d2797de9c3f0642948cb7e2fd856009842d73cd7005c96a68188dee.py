import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_channel_kernel(
    X, OUT,
    C, W, CW,
    BCW,
    BCW_TILES,
    TILE,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused max-over-channel (dim=1) + log2, keeping the channel dim as size 1.

    grid = (BCW_TILES, C).
      pid0 -> one contiguous output tile of BCW = B*C*W*W elements (B*N*W)
      pid1 -> the channel c (C) that owns the reduction for that tile.
    The reduction axis C (size 128) is laid out as a leading stride-1 vector of
    shape (BCW_TILES, C).  Each program owns a 2-D tile (TILE x C) of that plane
    and walks its rows by stepping BCW_TILES * C apart, so every element is read
    exactly once and the C values of each column are coalesced / vectorized.
    Per column: max over the TILE rows, then log2 -> one output element.
    """
    pid0 = tl.program_id(0)
    c = tl.program_id(1)

    cvec = tl.arange(0, C)                       # (C,)  reduction axis
    tvec = tl.arange(0, TILE)                    # (TILE,) tile rows
    col = tl.arange(0, BLOCK_SIZE)               # (BLOCK_SIZE,) columns

    tile_start = pid0 * TILE                     # first row index in this tile
    # column base = (tile_start * C + c) + col * C
    base = tile_start * C + c
    tile_ptr = X + (base + col[:, None] * C) + cvec[None, :]   # (BLOCK_SIZE, C)
    tile_ok = col[:, None] < BCW_TILES           # (BLOCK_SIZE, 1)

    # --- reduction: max over the reduction axis (C) per column ----------------
    acc = tl.full((BLOCK_SIZE,), float("-inf"), dtype=X.dtype.element_ty)
    for r in range(0, TILE, BLOCK_SIZE):
        off = tile_start + r + col
        ok = off < BCW_TILES
        ptrs = X + (base + off[:, None] * C) + cvec[None, :]   # (BLOCK_SIZE, C)
        vals = tl.load(ptrs, mask=ok[:, None], other=float("-inf"))
        col_max = tl.reduce(vals, 1, tl.maximum)               # (BLOCK_SIZE,)
        acc = tl.maximum(acc, col_max)

    # --- apply log2 and store (channel dim kept as size 1) --------------------
    res = tl.log2(acc)
    optr = OUT + (base + col * C)
    tl.store(optr, res, mask=col < BCW_TILES)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        N = B * H * W
        CW = C * W
        BCW = B * C * W * W            # columns of the reduction plane
        BCW_TILES = BCW // C           # rows of the reduction plane (B*N*W)

        dev = x.device
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=dev)

        TILE = 128                     # rows handled per program
        grid0 = (BCW_TILES + TILE - 1) // TILE
        _max_log2_channel_kernel[(grid0, C)](
            x, out, C, W, CW, BCW, BCW_TILES, TILE,
            BLOCK_SIZE=64,
        )
        return out


def get_inputs():
    x = torch.randn(64, 128, 512, 1024)
    return [x]


def get_init_inputs():
    return []
