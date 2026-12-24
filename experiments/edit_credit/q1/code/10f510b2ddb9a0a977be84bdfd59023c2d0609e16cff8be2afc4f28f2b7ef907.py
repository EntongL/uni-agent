import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N, repeat, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Load the whole column block for one row-tile into registers, then
    # perform an in-register insertion sort over the M rows.
    col_off = tl.arange(0, BLOCK_N)
    # gather all M rows
    rows = tl.arange(0, BLOCK_M)
    mask_n = col_off < N
    # Load full matrix tile: shape [BLOCK_M, BLOCK_N]
    data = tl.load(x_ptr + rows[:, None] * N + col_off[None, :],
                   mask=mask_n[None, :], other=0.0)
    # Insertion sort along axis 0 (rows), producing sorted rows.
    # We sort by doing a full selection: for each output row i, find min of remaining.
    # Simpler: use tl.sort along axis 0.
    sorted_data = tl.sort(data, dim=0)
    # repeat_interleave along dim 0 by `repeat`
    # output row index r in [0, M*repeat): source row = r // repeat
    out_rows = tl.arange(0, BLOCK_M * repeat)
    src_rows = out_rows // repeat
    # gather from sorted_data: need indexed gather along axis 0
    # Build mask for valid source rows
    valid_src = src_rows < M
    # For each output row, pick the corresponding sorted row.
    # We can do this by broadcasting: result[out_row, col] = sorted_data[src_row, col]
    # Use a reduction-free gather via where over the row axis.
    # Create a 2D selector: sel[i, j] = 1 if i == src_rows[j]
    # Instead, loop is not allowed easily; use tl.where with equality matrix.
    # equality matrix shape [BLOCK_M, BLOCK_M*repeat]
    eq = (rows[:, None] == src_rows[None, :])  # [BLOCK_M, BLOCK_M*repeat]
    # Multiply sorted_data [BLOCK_M, BLOCK_N] by eq [BLOCK_M, BLOCK_M*repeat]
    # result[j, n] = sum_i eq[i, j] * sorted_data[i, n]
    # eq * sorted_data[:, :, None] -> [BLOCK_M, BLOCK_M*repeat, BLOCK_N]
    gathered = tl.sum(tl.where(eq[:, :, None], sorted_data[:, None, :], 0.0), axis=0)
    # gathered shape [BLOCK_M*repeat, BLOCK_N]
    out_mask_n = mask_n
    tl.store(out_ptr + out_rows[:, None] * N + col_off[None, :],
             gathered, mask=out_mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((M * repeat, N), dtype=x.dtype, device=x.device)
        BLOCK_M = M
        BLOCK_N = tl.next_power_of_2(N)
        _sort_and_repeat_kernel[(1,)](
            x, out, M, N, repeat,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
