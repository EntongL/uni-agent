import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowmax16(v):
    # Reduce the contiguous 16-lane row (shape (TILE,16)) to its elementwise max
    # (shape (TILE,)) with a deterministic tree of tl.maximum.  Shape-preserving
    # (TILE,1) ops never broadcast across rows, so every column keeps its own 16
    # values.  No tl.reduce, so it is portable across Triton toolchains.
    x0 = v[:, 0:1]
    x1 = v[:, 1:2]
    x2 = v[:, 2:3]
    x3 = v[:, 3:4]
    x4 = v[:, 4:5]
    x5 = v[:, 5:6]
    x6 = v[:, 6:7]
    x7 = v[:, 7:8]
    x8 = v[:, 8:9]
    x9 = v[:, 9:10]
    xa = v[:, 10:11]
    xb = v[:, 11:12]
    xc = v[:, 12:13]
    xd = v[:, 13:14]
    xe = v[:, 14:15]
    xf = v[:, 15:16]
    a = tl.maximum(x0, x1)
    b = tl.maximum(x2, x3)
    c = tl.maximum(x4, x5)
    d = tl.maximum(x6, x7)
    e = tl.maximum(x8, x9)
    f = tl.maximum(xa, xb)
    g = tl.maximum(xc, xd)
    h = tl.maximum(xe, xf)
    i = tl.maximum(a, b)
    j = tl.maximum(c, d)
    k = tl.maximum(e, f)
    l = tl.maximum(g, h)
    m = tl.maximum(i, j)
    n = tl.maximum(k, l)
    return tl.maximum(m, n)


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
    the C=128 contiguous channel values (x[b,c,h,w] is contiguous in c).  For
    each column the 128 values are loaded as one fully-vectorized contiguous row
    and reduced to a max by a tree of tl.maximum (no tl.reduce).  log2 of that
    max is stored.  C and W stay runtime ints, so tl.arange is never fed a
    non-constexpr shape.
    """
    pid = tl.program_id(0)
    col = tl.arange(0, TILE)                 # (TILE,) output columns in this tile
    base = pid * TILE + col                  # (TILE,) global column indices

    a16 = tl.arange(0, 16)
    acc = tl.full((TILE,), float("-inf"), dtype=X.dtype.element_ty)
    for c in range(C):
        rowbase = base * CW + c              # (TILE,) start of the c-th contiguous row
        row = tl.load(X + rowbase[:, None] + a16[None, :])   # (TILE,16)
        acc = tl.maximum(acc, _rowmax16(row))                # (TILE,)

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
