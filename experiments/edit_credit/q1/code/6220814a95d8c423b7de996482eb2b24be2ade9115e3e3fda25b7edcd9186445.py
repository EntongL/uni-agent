import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)

    # cumsum along dim 0 (rows)
    cum = tl.cumsum(x, axis=0)

    # Sort along axis 0 (rows) using iterative min extraction.
    # For each output row k, find the min of the remaining rows.
    # We process this element-wise across columns using a loop.
    # Since M is small (<= BLOCK_M), we do M iterations.
    # remaining = cum (BLOCK_M, BLOCK_N)
    remaining = cum
    for k in range(0, BLOCK_M):
        # Find the row index of the min along axis 0 for each column
        # Use a large value for masked-out rows so they aren't selected
        masked_remaining = tl.where(mask_m[:, None], remaining, float('inf'))
        min_val = tl.min(masked_remaining, axis=0)  # (BLOCK_N,)
        # Store this min value at row k
        out_row = tl.where(mask_n, min_val, 0.0)
        tl.store(out_ptr + k * N + cols, out_row, mask=mask_n)
        # Remove the selected row: set it to inf so it won't be selected again
        # Find which row had the min (first occurrence)
        is_min = (masked_remaining == min_val[None, :]) & mask_m[:, None]
        # For each column, zero out one occurrence of the min
        # Use cumulative count to pick the first occurrence
        cum_count = tl.cumsum(is_min.to(tl.int32), axis=0)
        first_occurrence = is_min & (cum_count == 1)
        remaining = tl.where(first_occurrence, float('inf'), remaining)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_sort_kernel[(1,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
