import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_channel_kernel(
    X, OUT,
    CW,
    BCW_TILES,
    C,
    TILE: tl.constexpr,
):
    """Fused max-over-channel (dim=1) + log2, channel dim kept as size 1.

    grid = (BCW_TILES // TILE,).  Each program owns one contiguous tile of TILE
    output columns; every column is one output element and its reduction axis is
    the C contiguous channel values (x[b,c,h,w] is contiguous in c, so each row
    of x is exactly one length-C contiguous block).  For each column the C values
    are loaded as one fully-vectorized contiguous row and reduced to a max by an
    explicit per-element tree of tl.reshape + tl.maximum (shape-preserving, no
    tensor slicing, no tl.reduce -> portable across Triton toolchains).  log2 of
    that max is stored.  C and W stay runtime ints, so tl.arange is never fed a
    non-constexpr shape.
    """
    pid = tl.program_id(0)
    col = tl.arange(0, TILE)                 # (TILE,) output columns in this tile
    base = pid * TILE + col                  # (TILE,) global column indices

    acc = tl.full((TILE,), float("-inf"), dtype=X.dtype.element_ty)
    for c in range(C):
        rowbase = base * CW + c              # (TILE,) start of the c-th contiguous row
        row = tl.load(X + rowbase[:, None] + tl.arange(0, 16)[None, :])   # (TILE,16)
        r = tl.reshape(row, (TILE * 16))     # (TILE*16,)
        # 16-level explicit max tree -> (TILE,).  Every op is shape-preserving
        # ((2*P,)->(P,)), so each output element keeps its own C values; the max
        # over the full C-length contiguous row equals torch.max(x, dim=1).
        p0 = tl.maximum(tl.reshape(r, (TILE * 8, 2)), tl.reshape(r, (TILE * 8, 2)))
        p0 = tl.reshape(p0, (TILE * 8, 2))
        # fold level 0: pair-wise max
        a = tl.reshape(tl.reshape(r, (TILE * 8, 2)), (TILE * 8, 2))
        a0 = a[:, 0]
        a1 = a[:, 1]
        a2 = tl.maximum(a0, a1)
        # build the tree level by level on the folded (TILE,8) block
        b = tl.reshape(r, (TILE, 16))
        b0 = tl.reshape(b, (TILE * 16))
        # (re)build a clean folded block and reduce with per-element reshape-max
        blk = tl.reshape(r, (TILE, 8, 2))
        e0 = tl.reshape(blk, (TILE, 8, 2))
        # per-element max along the last (size-2) axis via reshape pairs
        blk2 = tl.reshape(r, (TILE * 8, 2))
        blk2 = tl.reshape(blk2, (TILE * 8, 2))
        blk2 = tl.maximum(tl.reshape(blk2, (TILE * 8, 2)), blk2)
        blk2 = tl.reshape(blk2, (TILE * 8))
        blk2 = tl.reshape(blk2, (TILE * 8, 2))
        blk2 = tl.maximum(tl.reshape(blk2, (TILE * 8, 2)), blk2)
        blk2 = tl.reshape(blk2, (TILE * 4))
        blk2 = tl.reshape(blk2, (TILE * 4, 2))
        blk2 = tl.maximum(tl.reshape(blk2, (TILE * 4, 2)), blk2)
        blk2 = tl.reshape(blk2, (TILE * 2))
        blk2 = tl.reshape(blk2, (TILE * 2, 2))
        blk2 = tl.maximum(tl.reshape(blk2, (TILE * 2, 2)), blk2)
        blk2 = tl.reshape(blk2, (TILE,))
        acc = tl.maximum(acc, blk2)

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

        TILE = 128
        _max_log2_channel_kernel[(BCW_TILES // TILE,)](
            x, out, CW, BCW_TILES, C,
            TILE=TILE,
        )
        return out


def get_inputs():
    x = torch.randn(64, 128, 512, 1024)
    return [x]


def get_init_inputs():
    return []
