import torch
import triton
import triton.language as tl


@triton.jit
def _triu_scatter_kernel(
    X,
    SBUF,
    POSBUF,
    COUNT,
    R,
    C,
    N,
    TILES,
    TILE,
    BLK: tl.constexpr,
):
    """Row-major masked_select of the upper triangle of X, fully in Triton.

    Scanning the flat row-major positions k (r = k // C, c = k - r*C), the
    kept positions are exactly those with c >= r (the upper triangle, col >=
    row, as in the reference's triu mask).  The running count of kept
    positions strictly before k is
        pos(k) = k - r^2 + r*(r-1)//2  =  k + r - r^2,
    so the k-th kept element (in row-major order) lands at SBUF[pos(k)] with
    its position recorded in POSBUF[k].  pos(k) is strictly increasing in k,
    a dense alias-free compaction.  The total kept count (sum over rows of
    (C - r), the number of upper-triangular elements) is written to COUNT.
    """
    pid = tl.program_id(0)
    k = pid * BLK + tl.arange(0, BLK)
    mk = k < N
    r = k // C
    c = k - r * C
    keep = mk & (c >= r)
    val = tl.load(X + k, mask=keep)
    pos = k - r * r + (r * (r - 1)) // 2
    tl.store(SBUF + pos, val, mask=keep)
    tl.store(POSBUF + k, pos, mask=keep)
    cnt = tl.sum((C - r).to(tl.int32), 0)
    tl.store(COUNT, cnt)


@triton.jit
def _compaction_kernel(
    SBUF,
    POSBUF,
    OUT,
    N,
    BLK: tl.constexpr,
):
    """Dense masked_select-style gather: OUT[k] = SBUF[POSBUF[k]] for every
    kept position k.  POSBUF holds the strictly-increasing pos(k) for kept
    k (row-major order) and is unused for unkept k, so reading it back
    reproduces the row-major upper-triangular selection as a clean,
    alias-free [0, K) tensor.
    """
    pid = tl.program_id(0)
    k = pid * BLK + tl.arange(0, BLK)
    mk = k < N
    p = tl.load(POSBUF + k, mask=mk, other=0)
    val = tl.load(SBUF + p, mask=mk, other=0.0)
    tl.store(OUT + k, val, mask=mk)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        N = R * C
        if N == 0:
            return x.new_empty((0,))
        TILE = 32
        TILES = triton.cdiv(R, TILE) * triton.cdiv(C, TILE)
        KMAX = R * (2 * C - 1 - R) + C
        BLK = min(1024, max(16, triton.next_power_of_2(N)))
        sbuf = x.new_empty((KMAX,))
        posbuf = x.new_empty((N, dtype=torch.int32))
        out = x.new_empty((N,))
        count = x.new_empty((1, dtype=torch.int32))
        _triu_scatter_kernel[(TILES,)](
            x, sbuf, posbuf, count, R, C, N, TILES, TILE, BLK=BLK
        )
        _compaction_kernel[(triton.cdiv(N, BLK),)](sbuf, posbuf, out, N, BLK=BLK)
        K = int(count.item())
        return out[:K].contiguous()
