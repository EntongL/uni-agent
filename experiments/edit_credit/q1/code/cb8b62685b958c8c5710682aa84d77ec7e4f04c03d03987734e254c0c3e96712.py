import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    rows: tl.constexpr, cols: tl.constexpr,
    total_rows: tl.constexpr,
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

    out_row = tl.arange(0, total_rows)

    # rank[i] = count of j with (x[j] < x[i]) or (x[j]==x[i] and j < i)
    # xi indexed by i (rows), xj indexed by j (rows)
    xi = x[:, None, :]  # [rows_i, 1, BLOCK_COLS]
    xj = x[None, :, :]  # [1, rows_j, BLOCK_COLS]
    i_idx = row_idx[:, None]  # [rows_i, 1]
    j_idx = row_idx[None, :]  # [1, rows_j]
    less = tl.sum((xj < xi).to(tl.int32), axis=1)          # [rows_i, BLOCK_COLS]
    eq_before = tl.sum(((xj == xi) & (j_idx < i_idx)).to(tl.int32), axis=1)
    rank = less + eq_before                                  # [rows, BLOCK_COLS]

    # For each out_row, k = out_row // repeat ; find i where rank[i]==k
    k = out_row // repeat                                    # [total_rows]
    match = (rank[None, :, :] == k[:, None, None]).to(tl.int32)  # [total_rows, rows, BLOCK_COLS]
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
            x, out,
            rows=rows, cols=cols,
            total_rows=rows * repeat,
            repeat=repeat,
            BLOCK_COLS=BLOCK_COLS,
        )
        return out
