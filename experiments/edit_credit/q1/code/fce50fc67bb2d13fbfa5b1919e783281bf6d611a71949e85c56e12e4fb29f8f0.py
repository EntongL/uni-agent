import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    repeats, dim,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # x is 2D: (n_rows, n_cols)
    # out shape: dim==0 -> (n_rows*repeats, n_cols); dim==1 -> (n_rows, n_cols*repeats)
    pid = tl.program_id(0)

    if dim == 0:
        # out row r = x row (r // repeats)
        row_start = pid * BLOCK_ROWS
        row_off = row_start + tl.arange(0, BLOCK_ROWS)
        col_off = tl.arange(0, BLOCK_COLS)
        row_mask = row_off < (n_rows * repeats)
        col_mask = col_off < n_cols
        src_row = row_off // repeats
        mask = row_mask[:, None] & col_mask[None, :]
        vals = tl.load(x_ptr + src_row[:, None] * n_cols + col_off[None, :],
                       mask=mask, other=0.0)
        out_off = row_off[:, None] * n_cols + col_off[None, :]
        tl.store(out_ptr + out_off, vals, mask=mask)
    else:
        # out col c = x col (c // repeats)
        row_off = tl.arange(0, BLOCK_ROWS)
        col_start = pid * BLOCK_COLS
        col_off = col_start + tl.arange(0, BLOCK_COLS)
        row_mask = row_off < n_rows
        col_mask = col_off < (n_cols * repeats)
        src_col = col_off // repeats
        mask = row_mask[:, None] & col_mask[None, :]
        vals = tl.load(x_ptr + row_off[:, None] * n_cols + src_col[None, :],
                       mask=mask, other=0.0)
        out_off = row_off[:, None] * (n_cols * repeats) + col_off[None, :]
        tl.store(out_ptr + out_off, vals, mask=mask)


@triton.jit
def _nansum_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    dim,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # x is 2D (n_rows, n_cols); out is 1D
    if dim == 0:
        # sum over rows -> out[c]
        c = tl.program_id(0)
        row_off = tl.arange(0, BLOCK_ROWS)
        total = tl.zeros([BLOCK_ROWS], dtype=x_ptr.dtype.element_ty)
        # sum column c over all rows in blocks
        for r0 in range(0, n_rows, BLOCK_ROWS):
            r = r0 + row_off
            mask = (r < n_rows)
            vals = tl.load(x_ptr + r * n_cols + c, mask=mask, other=0.0)
            vals = tl.where(tl.math.isnan(vals), 0.0, vals)
            total += vals
        tl.store(out_ptr + c, tl.sum(total))
    else:
        # sum over cols -> out[r]
        r = tl.program_id(0)
        col_off = tl.arange(0, BLOCK_COLS)
        total = tl.zeros([BLOCK_COLS], dtype=x_ptr.dtype.element_ty)
        for c0 in range(0, n_cols, BLOCK_COLS):
            c = c0 + col_off
            mask = (c < n_cols)
            vals = tl.load(x_ptr + r * n_cols + c, mask=mask, other=0.0)
            vals = tl.where(tl.math.isnan(vals), 0.0, vals)
            total += vals
        tl.store(out_ptr + r, tl.sum(total))


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            x = x.unsqueeze(0)
        n_rows, n_cols = x.shape
        repeats = self.repeats
        dim = self.dim

        # Step 1: repeat_interleave
        if dim == 0:
            r_rows, r_cols = n_rows * repeats, n_cols
        else:
            r_rows, r_cols = n_rows, n_cols * repeats
        rep = torch.empty((r_rows, r_cols), dtype=x.dtype, device=x.device)

        BLOCK_ROWS = 32
        BLOCK_COLS = 32
        if dim == 0:
            grid = (triton.cdiv(r_rows, BLOCK_ROWS),)
        else:
            grid = (triton.cdiv(r_cols, BLOCK_COLS),)
        _repeat_interleave_nansum_kernel[grid](
            x, rep, n_rows, n_cols, repeats, dim,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )

        # Step 2: nansum
        if dim == 0:
            out = torch.empty((r_cols,), dtype=x.dtype, device=x.device)
            sum_grid = (r_cols,)
        else:
            out = torch.empty((r_rows,), dtype=x.dtype, device=x.device)
            sum_grid = (r_rows,)
        _nansum_kernel[sum_grid](
            rep, out, r_rows, r_cols, dim,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )

        if ndim == 1:
            out = out.squeeze(0)
        return out
