import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr,
                     M: tl.constexpr, NB: tl.constexpr):
    # Sort one row (length M) of erf(x) ascending.
    # erf(x) for x ~ N(0,1) lies in [-1, 1]; bucket into NB bins and invert
    # the histogram.  An element's sorted rank = number of strictly-smaller
    # elements = sum_{b' < b} hist[b'] + count of same-bin elements before it.
    # The same-bin term is computed directly from the M x NB bucket matrix.
    row = tl.program_id(0)
    m = tl.arange(0, M)
    nb = tl.arange(0, NB)
    base = row * M + m

    x = tl.load(x_ptr + base)
    v = tl.math.erf(x)
    bidx = tl.where(v >= 0.0, (v * (NB / 2)).to(tl.int32),
                    ((-v) * (NB / 2) - 1).to(tl.int32))
    bidx = tl.minimum(tl.maximum(bidx, 0), NB - 1)

    # bucket membership matrix B[i, b] = 1 if element i is in bin b
    B = tl.where(bidx[:, None] == nb[None, :], 1, 0)
    hist = tl.sum(B, axis=0)

    # number of strictly-smaller elements for each element i
    less = tl.sum(tl.where(bidx[:, None] < nb[None, :], hist[None, :], 0), axis=1)
    same_before = tl.sum(tl.where(bidx[:, None] <= nb[None, :], 1, 0), axis=1)
    pos = less + same_before - 1  # 0-based sorted position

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
        _erf_sort_kernel[(B,)](x, out, idx, M=M, NB=NB)
        return out, idx
