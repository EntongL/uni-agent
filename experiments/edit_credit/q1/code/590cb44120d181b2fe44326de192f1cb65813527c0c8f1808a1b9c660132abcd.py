import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(x_ptr, out_ptr, N, M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (N, M). Compute cumsum along dim 0, then sort (ascending) along dim 0.
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M)
    mask_n = offs_n < N
    # shape (BLOCK_N, M): rows = N rows of x
    x = tl.load(x_ptr + offs_n[:, None] * M + offs_m[None, :],
                mask=mask_n[:, None], other=0.0)
    # cumsum along dim 0 (rows)
    c = tl.cumsum(x, axis=0)
    # selection sort: out[r] = r-th smallest = min of the top-r elements
    # (elements with index < r). Place each rank's min in its own row using a
    # cumsum-based rank mask (no comparisons beyond offs_n < r):
    #   rankmask = cumsum(offs_n < r, axis=0) is 1 at row r, 0 elsewhere.
    # rankmask is indexed by the row axis (offs_n), so it broadcasts as (BLOCK_N, 1).
    # Accumulate with += so each rank's row is written once and preserved.
    out = tl.zeros((BLOCK_N, M), dtype=c.dtype)
    for r in tl.range(0, BLOCK_N):
        top = (offs_n < r)[:, None]
        vals = tl.where(top, c, 1e30)
        m = tl.min(vals, axis=0)  # shape (M,)
        rankmask = tl.cumsum((offs_n < r).to(tl.int32), axis=0)  # shape (BLOCK_N,), 1 at row r
        out += tl.where(rankmask[:, None] == 1, m[None, :], 0.0)
    tl.store(out_ptr + offs_n[:, None] * M + offs_m[None, :], out,
             mask=mask_n[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, M = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_sort_kernel[(1,)](x, out, N, M, BLOCK_N=BLOCK_N)
        return out
