import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(x_ptr, out_ptr, N, R, COLS, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * BLOCK_ROWS
    if row0 >= N:
        return
    rows = row0 + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < N
    cols = tl.arange(0, BLOCK_COLS)
    col_mask = cols < COLS
    mask = row_mask[:, None] & col_mask[None, :]
    vals = tl.load(x_ptr + rows[:, None] * COLS + cols[None, :], mask=mask, other=0.0)
    # sort along dim 0 (rows)
    sorted_vals = tl.sort(vals, dim=0)
    # repeat_interleave each row R times along dim 0
    # output row index = r * R + k, where r in [0, N), k in [0, R)
    # for this block of output rows [row0, row0+BLOCK_ROWS)
    # source row = out_row // R, k = out_row % R
    out_rows = row0 + tl.arange(0, BLOCK_ROWS)
    out_row_mask = out_rows < N * R
    src_row = out_rows // R
    src_mask = (out_row_mask & (src_row < N))[:, None] & col_mask[None, :]
    # gather from sorted_vals: we need sorted row src_row
    # load the full sorted column block for src rows
    src_rows = src_row  # shape [BLOCK_ROWS]
    # We need to index sorted_vals by src_row. Since sorted_vals is [BLOCK_ROWS, BLOCK_COLS]
    # and covers rows [row0, row0+BLOCK_ROWS) of sorted output, but src_row ranges over
    # [row0//R, (row0+BLOCK_ROWS)//R) which may not align. Instead, reload from a temp.
    # Simpler: store sorted to out directly for rows [0, N), then do repeat in same kernel.
    # Actually let's just do the full thing: compute sorted for all N rows is expensive.
    # Alternative: since R is constant, output row o maps to sorted row o//R.
    # We need sorted_vals at row (o//R - 0) but our block only sorted rows [row0, row0+BLOCK_ROWS).
    # So we need a different approach: sort each column independently across all N rows.
    pass


@triton.jit
def _sort_rows_kernel(x_ptr, tmp_ptr, N, COLS, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    # Sort each column independently across N rows.
    # Grid: one program per column-block. Each program loads [N, BLOCK_COLS], sorts rows, stores.
    pid = tl.program_id(0)
    col0 = pid * BLOCK_COLS
    cols = col0 + tl.arange(0, BLOCK_COLS)
    col_mask = cols < COLS
    rows = tl.arange(0, BLOCK_ROWS)
    row_mask = rows < N
    mask = row_mask[:, None] & col_mask[None, :]
    vals = tl.load(x_ptr + rows[:, None] * COLS + cols[None, :], mask=mask, other=0.0)
    sorted_vals = tl.sort(vals, dim=0)
    tl.store(tmp_ptr + rows[:, None] * COLS + cols[None, :], sorted_vals, mask=mask)


@triton.jit
def _repeat_interleave_kernel(tmp_ptr, out_ptr, N, R, COLS, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    # out_row = r * R + k, value = tmp[r]
    pid = tl.program_id(0)
    out_row0 = pid * BLOCK_ROWS
    out_rows = out_row0 + tl.arange(0, BLOCK_ROWS)
    out_mask = out_rows < N * R
    src_rows = out_rows // R
    cols = tl.arange(0, BLOCK_COLS)
    col_mask = cols < COLS
    mask = out_mask[:, None] & col_mask[None, :]
    vals = tl.load(tmp_ptr + src_rows[:, None] * COLS + cols[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + out_rows[:, None] * COLS + cols[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, COLS = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, COLS), dtype=x.dtype, device=x.device)
        tmp = torch.empty((N, COLS), dtype=x.dtype, device=x.device)

        BLOCK_COLS = triton.next_power_of_2(COLS)
        BLOCK_ROWS = triton.next_power_of_2(N)

        _sort_rows_kernel[(COLS // BLOCK_COLS,)](
            x, tmp, N, COLS,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        _repeat_interleave_kernel[(triton.cdiv(N * R, 64),)](
            tmp, out, N, R, COLS,
            BLOCK_ROWS=64, BLOCK_COLS=BLOCK_COLS,
        )
        return out
