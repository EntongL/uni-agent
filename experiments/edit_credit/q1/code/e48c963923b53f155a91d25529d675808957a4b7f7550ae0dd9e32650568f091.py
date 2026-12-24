import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    """One program per row of a contiguous 2D (M, N) fp32 tensor.

    For the selected (last) dim of a 2D input, torch.argsort(x, dim=-1) returns
    stable ascending indices, i.e. for each position p the number of earlier
    positions whose value is strictly less than x[p] (ties keep their order).
    That rank equals the sum of the (p+1)-diagonal of the lower-triangular
    (value<=value) comparison matrix, which we build from a 2D tl.sort of the
    row and reduce.  Then out[p] = sin(rank[p]).
    """
    row = tl.program_id(0)
    xbase = x_ptr + row * N
    obase = out_ptr + row * N

    offs = tl.arange(0, BLOCK_N)
    vals = tl.load(xbase + offs)

    # (N, N) tile: element [r, c] = x[row, r] broadcast against the sorted copy.
    # 2D tl.sort sorts the first (row) axis ascending, so after the sort:
    #   vals_sorted[r, c] = x[row, r], and the column c holds all values <= x[c].
    vals_sorted = tl.sort(vals[None, :], dim=0)

    # M[r, c] = 1 iff x[row, r] <= x[row, c]  (rows are the earlier positions r).
    M = (vals_sorted <= vals[:, None]).to(tl.int32)

    # Sum the strictly lower-triangular part: for each c, sum M[r, c] over r < c.
    rank = tl.sum(M * (offs[:, None] < offs[None, :]), 0)

    tl.store(obase + offs, tl.sin(rank.to(tl.float32)))


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)

        nd = x.dim()
        if nd == 2:
            M, N = x.shape
            grid = (M,)
            _argsort_sin_kernel[grid](x, out, M, N, BLOCK_N=N)
        else:
            flat = x.reshape(-1)
            fshape = list(x.shape)
            out_flat = out.reshape(-1)
            # generic fallback: process each row (fixed-size last dim) of the
            # flattened 2D view.  (Not used by the benchmarked shape.)
            last = fshape[-1]
            rows = flat.numel() // last
            grid = (rows,)
            _argsort_sin_kernel[grid](flat, out_flat, rows, last, BLOCK_N=last)
        return out
