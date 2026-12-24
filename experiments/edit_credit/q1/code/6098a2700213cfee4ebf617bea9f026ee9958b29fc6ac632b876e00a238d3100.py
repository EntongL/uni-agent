import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_kernel(x_ptr, tmp_ptr, N, COLS, BLOCK_ROWS: tl.constexpr, CHUNK: tl.constexpr):
    # Sort each column independently across N rows (dim 0).
    # Load transposed so the row axis is the last (minor) dim for tl.sort.
    # Process columns in chunks of CHUNK to keep the tile small.
    rows = tl.arange(0, BLOCK_ROWS)
    row_mask = rows < N
    for c0 in range(0, COLS, CHUNK):
        cols = c0 + tl.arange(0, CHUNK)
        col_mask = cols < COLS
        # load [CHUNK, BLOCK_ROWS]: element (c, r) = x[r, c]
        vals = tl.load(x_ptr + rows[None, :] * COLS + cols[:, None],
                       mask=col_mask[:, None] & row_mask[None, :], other=0.0)
        # sort along last dim (rows)
        sorted_vals = tl.sort(vals, dim=1)
        # store back transposed: tmp[r, c] = sorted_vals[c, r]
        tl.store(tmp_ptr + rows[None, :] * COLS + cols[:, None], sorted_vals,
                 mask=col_mask[:, None] & row_mask[None, :])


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

        _sort_rows_kernel[(1,)](
            x, tmp, N, COLS,
            BLOCK_ROWS=BLOCK_ROWS, CHUNK=32,
        )
        _repeat_interleave_kernel[(triton.cdiv(N * R, 64),)](
            tmp, out, N, R, COLS,
            BLOCK_ROWS=64, BLOCK_COLS=BLOCK_COLS,
        )
        return out
