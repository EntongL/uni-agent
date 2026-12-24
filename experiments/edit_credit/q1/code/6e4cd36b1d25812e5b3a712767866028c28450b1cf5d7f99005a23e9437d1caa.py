import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_all_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    r,
    reduction_dim,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)

    if reduction_dim == 0:
        # Output has n_rows * r rows, n_cols cols.
        # out[pid_row, c] = all over r of x[pid_row // r, c]
        row = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        col = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        row_mask = row < n_rows * r
        col_mask = col < n_cols
        mask = row_mask[:, None] & col_mask[None, :]

        src_row = row // r
        acc = tl.full([BLOCK_ROWS, BLOCK_COLS], 1, tl.int8)
        for i in range(0, r):
            val = tl.load(x_ptr + (src_row[:, None] * n_cols + col[None, :]),
                          mask=mask, other=0.0)
            acc = acc & (val != 0).to(tl.int8)
        tl.store(out_ptr + row[:, None] * n_cols + col[None, :],
                 acc.to(tl.int8), mask=mask)
    else:
        # reduction along cols. Output has n_rows rows, n_cols * r cols.
        # out[row, pid_col*r + i] = x[row, pid_col] for all i
        row = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        col = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        row_mask = row < n_rows
        col_mask = col < n_cols
        mask = row_mask[:, None] & col_mask[None, :]

        val = tl.load(x_ptr + row[:, None] * n_cols + col[None, :],
                      mask=mask, other=0.0)
        result = (val != 0).to(tl.int8)
        for i in range(0, r):
            out_col = col * r + i
            tl.store(out_ptr + row[:, None] * (n_cols * r) + out_col[None, :],
                     result, mask=row_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            n_rows, n_cols = 1, x.shape[0]
        else:
            n_rows, n_cols = x.shape[0], x.shape[1]
        r = self.repeat_interleave_amount
        rd = self.reduction_dim

        if rd == 0:
            out_shape = (n_rows * r, n_cols)
        else:
            out_shape = (n_rows, n_cols * r)

        out = torch.empty(out_shape, dtype=torch.int8, device=x.device)

        BLOCK_ROWS = 16
        BLOCK_COLS = 32
        grid = (
            triton.cdiv(out_shape[0], BLOCK_ROWS),
            triton.cdiv(out_shape[1], BLOCK_COLS),
        )
        _repeat_interleave_all_kernel[grid](
            x, out,
            n_rows, n_cols,
            r,
            rd,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLS=BLOCK_COLS,
        )
        return out
