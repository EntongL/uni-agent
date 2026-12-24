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
    # explicit insertion sort along axis 0 (rows), ascending
    for i in tl.range(1, BLOCK_N):
        # element at row i
        ei = tl.where(offs_n == i, 1.0, 0.0)
        # rows strictly above i
        above = tl.where(offs_n < i, 1.0, 0.0)
        # current value at row i (broadcast across M)
        vi = tl.sum(c * ei, axis=0)  # shape (M,)
        # values in rows above i
        vals = c * above  # shape (BLOCK_N, M), zeros elsewhere
        # find the max among rows above i
        m = tl.max(vals, axis=0)  # shape (M,)
        # if vi < m, swap: put m at row i, vi at the row that held m
        swap = vi < m
        # row index holding the max (first occurrence)
        is_max = (vals == m[None, :]) & (above == 1.0)
        j = tl.sum(is_max.to(tl.int32) * offs_n[:, None], axis=0)  # shape (M,)
        # build new c:
        #   row i gets m where swap else vi
        #   row j gets vi where swap else unchanged
        new_i = tl.where(swap[None, :], m, vi)  # (M,)
        new_j = tl.where(swap[None, :], vi, m)  # (M,)
        at_i = (offs_n == i)[:, None]
        at_j = (offs_n == j[None, :])
        c = tl.where(at_i, new_i[None, :], c)
        c = tl.where(at_j, new_j[None, :], c)
    tl.store(out_ptr + offs_n[:, None] * M + offs_m[None, :], c,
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
