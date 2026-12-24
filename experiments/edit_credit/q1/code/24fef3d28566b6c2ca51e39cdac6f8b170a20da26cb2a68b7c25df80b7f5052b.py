import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(X, Y,
                        R, C,
                        BLOCK_SIZE: tl.constexpr):
    # Reference semantics (both along dim=0, i.e. the row axis):
    #   x = torch.cumsum(x, dim=0)   # inclusive prefix sum down each column
    #   x, _ = torch.sort(x, dim=0)  # ascending sort down each column
    #
    # Each program handles one column c.  It loads the R values of that column
    # into a 1D register tile, computes the inclusive prefix sum with tl.cumsum
    # (axis 0), then sorts the R values ascending using a rank-based (counting)
    # method that only needs elementwise ops and reductions, which Triton
    # supports cleanly and exactly.  BLOCK_SIZE is a power of two >= R; masked
    # lanes are +inf so they sort to the tail and never displace a valid value.
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < R
    col = tl.load(X + offs * C + c, mask=mask, other=0.0)
    # Inclusive prefix sum along the single axis.  Masked lanes are 0 and never
    # contribute to the running sum, so valid lanes match torch.cumsum(dim=0).
    cs = tl.cumsum(col, axis=0)
    # Masked lanes carry +inf so they sort to the tail.
    cs = tl.where(mask, cs, float("inf"))

    # Rank-based ascending sort with a stable (value, index) tiebreak.
    # For each lane i, its ascending rank = number of lanes j that precede i in
    # lexicographic (value, index) order:
    #   precedes(j, i) = (v_j < v_i) or (v_j == v_i and j < i)
    # rank_i = sum_j precedes(j, i)
    # The sorted value at position p is the value of the lane whose rank == p:
    #   out[p] = sum_i v_i * (rank_i == p)
    # Because masked lanes are +inf (the maximum), they occupy the top ranks
    # (positions R..BLOCK_SIZE-1) and are never stored (store is masked).
    idx2 = tl.arange(0, BLOCK_SIZE)
    v = cs
    vj = v[:, None]   # (BLOCK_SIZE, 1)
    vi = v[None, :]   # (1, BLOCK_SIZE)
    jj = idx2[:, None]
    ii = idx2[None, :]
    precedes = (vj < vi) | ((vj == vi) & (jj < ii))
    rank = tl.sum(precedes.to(tl.int32), axis=0)   # (BLOCK_SIZE,)
    out = tl.sum(tl.where(rank[None, :] == idx2[:, None], v[None, :], 0.0), axis=1)
    tl.store(Y + offs * C + c, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        y = torch.empty((R, C), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(R)
        grid = (C,)
        _cumsum_sort_kernel[grid](x, y, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
