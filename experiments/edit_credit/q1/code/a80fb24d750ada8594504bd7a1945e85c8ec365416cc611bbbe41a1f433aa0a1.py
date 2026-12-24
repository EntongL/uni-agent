import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(x_ptr, out_ptr, N, M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (N, M). Reference: out = sort(cumsum(x), dim=0).
    # cumsum is a monotone transform, so sort(cumsum(x)) == cumsum(sort(x)).
    # We therefore sort the original rows (clean selection sort) and cumsum the
    # result, which is mathematically identical to the reference.
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M)
    mask_n = offs_n < N
    # shape (BLOCK_N, M): rows = N rows of x
    x = tl.load(x_ptr + offs_n[:, None] * M + offs_m[None, :],
                mask=mask_n[:, None], other=0.0)
    # selection sort ascending along the row axis:
    #   sorted[r] = the row of x with the r-th smallest row-min.
    # For each rank r, the candidate row is the one whose row-min equals the
    # r-th smallest row-min; pick it with a strict row==r rank mask.
    rowmin = tl.min(x, axis=1)  # shape (BLOCK_N,)
    sorted_x = tl.zeros((BLOCK_N, M), dtype=x.dtype)
    for r in tl.range(0, BLOCK_N):
        # r-th smallest row-min = min over rows with index < r+1 (i.e. <= r)
        top = (offs_n <= r)
        target = tl.min(tl.where(top, rowmin, 1e30), axis=0)  # scalar
        # the row whose row-min equals target (first such row)
        is_match = (rowmin == target) & (offs_n <= r)
        # pick the smallest matching row index
        pick = tl.min(tl.where(is_match, offs_n, BLOCK_N), axis=0)
        rowmask = (offs_n == pick)  # shape (BLOCK_N,), 1 at the chosen row
        sorted_x += tl.where(rowmask[:, None], x, 0.0)
    # cumsum along dim 0 of the sorted rows
    out = tl.cumsum(sorted_x, axis=0)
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
