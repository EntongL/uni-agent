import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_all_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    reduction_dim,
    BLOCK: tl.constexpr,
):
    # Compute torch.all(torch.repeat_interleave(x, n, dim=rd), dim=rd).
    # Repeating along the reduced axis only duplicates each element, so the
    # all-reduction is equivalent to reducing x directly along that axis.
    # torch.all semantics: every element must be nonzero (True).
    if reduction_dim == 0:
        # Reduce along dim 0 -> output length n_cols.
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        col_mask = col < n_cols
        acc = tl.full([BLOCK], 1, dtype=tl.int32)
        for r in range(0, n_rows):
            v = tl.load(x_ptr + r * n_cols + col, mask=col_mask, other=1.0)
            acc = acc & (v != 0).to(tl.int32)
        tl.store(out_ptr + col, acc, mask=col_mask)
    else:
        # Reduce along dim 1 -> output length n_rows.
        row = tl.program_id(0)
        if row < n_rows:
            c = tl.arange(0, BLOCK)
            c_mask = c < n_cols
            v = tl.load(x_ptr + row * n_cols + c, mask=c_mask, other=1.0)
            acc = tl.min((v != 0).to(tl.int32), axis=0)
            tl.store(out_ptr + row, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            n_rows, n_cols = 1, x.shape[0]
        else:
            n_rows, n_cols = x.shape[0], x.shape[1]
        rd = self.reduction_dim
        out_len = n_cols if rd == 0 else n_rows
        out = torch.empty((out_len,), dtype=torch.bool, device=x.device)
        if rd == 0:
            grid = (triton.cdiv(n_cols, 32),)
        else:
            grid = (n_rows,)
        _repeat_interleave_all_kernel[grid](
            x, out, n_rows, n_cols, rd,
            BLOCK=32,
        )
        return out
