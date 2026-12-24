import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_all_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    r,
    reduction_dim,
    BLOCK_COLS: tl.constexpr,
):
    if reduction_dim == 0:
        # x is (n_rows, n_cols). repeat_interleave along dim 0 -> (n_rows*r, n_cols)
        # all(dim=0) -> (n_cols,): out[c] = all over all n_rows*r of x[row, c]
        pid_col = tl.program_id(0)
        col = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        col_mask = col < n_cols
        acc = tl.full([BLOCK_COLS], 1, tl.int8)
        for row in range(0, n_rows):
            for i in range(0, r):
                val = tl.load(x_ptr + row * n_cols + col, mask=col_mask, other=0.0)
                acc = acc & (val != 0).to(tl.int8)
        tl.store(out_ptr + col, acc, mask=col_mask)
    else:
        # x is (n_rows, n_cols). repeat_interleave along dim 1 -> (n_rows, n_cols*r)
        # all(dim=1) -> (n_rows,): out[row] = all over n_cols*r of x[row, c]
        row = tl.program_id(0)
        if row < n_rows:
            acc = 1
            for c in range(0, n_cols):
                for i in range(0, r):
                    val = tl.load(x_ptr + row * n_cols + c)
                    acc = acc & (val != 0).to(tl.int8)
            tl.store(out_ptr + row, acc.to(tl.int8))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size=32, repeat_interleave_amount=3, reduction_dim=0):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        r = self.repeat_interleave_amount
        rd = self.reduction_dim
        if x.dim() == 1:
            n_rows, n_cols = 1, x.shape[0]
        else:
            n_rows, n_cols = x.shape[0], x.shape[1]

        BLOCK_COLS = max(n_cols, 1)
        if rd == 0:
            out = torch.empty((n_cols,), dtype=torch.int8, device=x.device)
            grid = (triton.cdiv(n_cols, BLOCK_COLS),)
        else:
            out = torch.empty((n_rows,), dtype=torch.int8, device=x.device)
            grid = (triton.cdiv(n_rows, 1),)
        _repeat_interleave_all_kernel[grid](
            x, out,
            n_rows, n_cols, r, rd,
            BLOCK_COLS=BLOCK_COLS,
        )
        return out
