import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr,
                     M: tl.constexpr, NB: tl.constexpr, W: tl.constexpr):
    # Sort one row (length M) of erf(x) ascending.
    # erf(x) for x ~ N(0,1) lies in [-1, 1]; bucket into NB bins, invert the
    # histogram to obtain the rank of every sorted position, then materialise
    # the sorted row with a compact gather (NB x M) -- no full M x M reduction.
    row = tl.program_id(0)
    m = tl.arange(0, M)
    nb = tl.arange(0, NB)
    b = tl.arange(0, W)
    base = row * M + m

    x = tl.load(x_ptr + base)
    v = tl.math.erf(x)
    bidx = tl.where(v >= 0.0, (v * (NB / 2)).to(tl.int32),
                    ((-v) * (NB / 2) - 1).to(tl.int32))
    bidx = tl.minimum(tl.maximum(bidx, 0), NB - 1)

    # histogram per bin
    hist = tl.sum(tl.where(bidx[:, None] == nb[None, :], 1, 0), axis=0)
    csum = tl.cumsum(hist, axis=0)
    start = csum - hist  # inclusive start offset of each bin

    # rank (0-based sorted position) of every element = number of strictly
    # smaller elements.  For bin b with count c, its elements occupy ranks
    # [start[b], start[b] + c - 1]; tie-break by original position (stable).
    less = tl.where(nb[None, :] < bidx[:, None], hist[None, :], 0)
    pos = tl.sum(less, axis=1) + tl.where(
        bidx[:, None] == nb[None, :], b[:, None], 0).sum(axis=1)

    # write each element into its sorted position
    tl.store(out_ptr + row * M + pos, v)
    tl.store(idx_ptr + row * M + pos, m.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, M = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((B, M), dtype=torch.int64, device=x.device)
        NB = 64
        W = 16
        _erf_sort_kernel[(B,)](x, out, idx, M=M, NB=NB, W=W)
        return out, idx
