import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, Y, IDX, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + pid * N

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.erf(x)
    ia = offs.to(tl.int32)  # original index, stable tie-break (masked lanes hold -inf, sink)

    # Bitonic sort (ascending) via a transposed merge: each pass swaps lanes i and i^k
    # (k a power of two).  The direction alternates per lane, which tl.flip (bit-reversal
    # of the block) reproduces exactly, so a single flipped copy drives every pass.
    xfl = tl.flip(x)
    iaf = tl.flip(ia)

    k = 1
    while k < BLOCK_SIZE:
        # a = min, b = max of the (i, i^k) pair
        a = tl.minimum(x, xfl)
        b = tl.maximum(x, xfl)
        aia = tl.where(x <= xfl, ia, iaf)
        bia = tl.where(x <= xfl, iaf, ia)
        # reposition: a -> lane i^k, b -> lane i (bit-reversed layout)
        x = tl.where(offs & k, b, a)
        ia = tl.where(offs & k, bia, aia)
        xfl = tl.flip(x)
        iaf = tl.flip(ia)
        k = k * 2

    tl.store(Y + base + offs, x, mask=mask)
    tl.store(IDX + base + offs, ia.to(tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_kernel[(M,)](x, y, idx, N, BLOCK_SIZE=BLOCK_SIZE)
        return y, idx
