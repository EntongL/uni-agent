import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    rows, cols,
    repeat: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    col_off = pid * BLOCK_COLS
    col_mask = col_off + tl.arange(0, BLOCK_COLS) < cols

    row_idx = tl.arange(0, rows)
    col_idx = col_off + tl.arange(0, BLOCK_COLS)

    # Load full column(s): shape [rows, BLOCK_COLS]
    x = tl.load(x_ptr + row_idx[:, None] * cols + col_idx[None, :],
                mask=col_mask[None, :], other=0.0)

    # For each output row r (0..rows*repeat-1), find its position in the
    # stable-sorted order of the column, then map to the original row index.
    total_rows = rows * repeat
    out_row = tl.arange(0, total_rows)

    # rank of each original element in stable sort:
    #   rank[i] = count of j with (x[j] < x[i]) or (x[j]==x[i] and j < i)
    # For output row r, source rank k = r // repeat.
    # We need the original index i such that rank[i] == k.
    # Compute for each (i, k) whether rank[i] == k, then gather x[i].
    # rank[i] computed via pairwise compare over rows.
    # x_i = x[i] (rows), x_j = x[j]
    # less = (x_j < x_i) ; equal_before = (x_j == x_i) & (j < i)
    xi = x  # [rows, BLOCK_COLS]
    xj = x  # [rows, BLOCK_COLS]
    i_idx = row_idx[:, None]  # [rows,1]
    j_idx = row_idx[None, :]  # [1,rows]
    less = tl.sum((xj < xi).to(tl.int32), axis=1)          # [rows, BLOCK_COLS]
    eq_before = tl.sum(((xj == xi) & (j_idx < i_idx)).to(tl.int32), axis=1)
    rank = less + eq_before                                  # [rows, BLOCK_COLS]

    # For each out_row, k = out_row // repeat ; find i where rank[i]==k
    k = out_row // repeat                                    # [total_rows]
    match = (rank[None, :, :] == k[:, None, None]).to(tl.int32)  # [total_rows, rows, BLOCK_COLS]
    # gather x[i] where match
    result = tl.sum(match * x[None, :, :], axis=1)           # [total_rows, BLOCK_COLS]

    tl.store(out_ptr + out_row[:, None] * cols + col_idx[None, :],
             result, mask=col_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((rows * repeat, cols), device=x.device, dtype=x.dtype)
        BLOCK_COLS = 32
        grid = (cols // BLOCK_COLS,)
        _sort_and_repeat_kernel[grid](
            x, out, rows, cols,
            repeat=repeat,
            BLOCK_COLS=BLOCK_COLS,
        )
        return out
