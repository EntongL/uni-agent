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
    def __init__(self, input_size=1, repeat_interleave_amount=3, reduction_dim=0):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous().view(-1)
        r = self.repeat_interleave_amount
        rd = self.reduction_dim

        if rd == 0:
            n_cols = self.input_size
            n_rows = x.numel() // n_cols
            out_shape = (n_rows * r,)
            out = torch.empty(out_shape, dtype=torch.int8, device=x.device)
            grid = (triton.cdiv(out_shape[0], 1), 1)
            _repeat_interleave_all_kernel[grid](
                x, out,
                n_rows, n_cols,
                r,
                rd,
                BLOCK_ROWS=1,
                BLOCK_COLS=n_cols,
            )
        else:
            out_shape = (x.numel() * r,)
            out = torch.empty(out_shape, dtype=torch.int8, device=x.device)
            n_rows = 1
            n_cols = x.numel()
            grid = (triton.cdiv(out_shape[0], 1), 1)
            _repeat_interleave_all_kernel[grid](
                x, out,
                n_rows, n_cols,
                r,
                rd,
                BLOCK_ROWS=1,
                BLOCK_COLS=n_cols,
            )
        return out
