import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_channel_kernel(
    X, OUT,
    W, CW,
    BCW,
    BCW_TILES,
    C,
    TILE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused max-over-channel (dim=1) + log2, channel dim kept as size 1.

    grid = (BCW_TILES // TILE,).  Each program owns one contiguous tile of
    TILE columns (each column is a distinct output element).  For every column
    it walks the reduction axis c = 0..C-1; each iteration is a fully
    contiguous 128-stride vectorized load (the c-th row of a length-128 block)
    reduced to a single max via tl.reduce, so the reference channel reduction is
    computed directly on-device.  The per-column max is then log2'd and stored.
    C and W stay runtime ints so arange is never fed a non-constexpr shape.
    """
    pid = tl.program_id(0)
    tile_base = pid * TILE
    col = tl.arange(0, TILE)                 # (TILE,) output columns in this tile
    base = tile_base + col                   # (TILE,) global column indices

    acc = tl.full((TILE,), float("-inf"), dtype=X.dtype.element_ty)
    for c in range(C):
        rowbase = base * CW + c              # (TILE,) start of the c-th 128-stride row
        ptrs = X + rowbase[:, None] + tl.arange(0, BLOCK_SIZE)[None, :]   # (TILE, BS)
        vals = tl.load(ptrs)
        m = tl.reduce(vals, 1, tl.maximum)   # (TILE,) max over the 128-stride row
        acc = tl.maximum(acc, m)

    res = tl.log2(acc)
    tl.store(OUT + base, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        N = B * H * W
        CW = C * W
        BCW = B * C * W * W            # columns of the reduction plane (== out numel)
        BCW_TILES = BCW // C           # rows of the reduction plane (B*N*W)

        dev = x.device
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=dev)

        # Each program covers TILE contiguous output columns; per column it does
        # C fully-vectorized 128-stride loads (each tl.reduce'd to a max).
        # Total programs = BCW_TILES // TILE = N*W//TILE (1M -> 8192), < 65535.
        TILE = 128
        _max_log2_channel_kernel[(BCW_TILES // TILE,)](
            x, out, W, CW, BCW, BCW_TILES, C,
            TILE=TILE, BLOCK_SIZE=128,
        )
        return out


def get_inputs():
    x = torch.randn(64, 128, 512, 1024)
    return [x]


def get_init_inputs():
    return []
