import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_rows_kernel(x_ptr, out_ptr, row_len, scalar, BLOCK: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start = row_idx * row_len
    offs = tl.arange(0, BLOCK)
    mask = offs < row_len
    vals = tl.load(x_ptr + row_start + offs, mask=mask, other=float('inf')) + scalar

    # Selection sort: for each position i, find min in vals[i..BLOCK-1], swap.
    for i in tl.range(0, BLOCK):
        min_val = tl.min(tl.where(offs >= i, vals, float('inf')))
        min_pos = tl.min(tl.where((offs >= i) & (vals == min_val), offs, BLOCK))
        cur_val = tl.sum(tl.where(offs == i, vals, 0.0))
        vals = tl.where(offs == i, min_val, vals)
        vals = tl.where(offs == min_pos, cur_val, vals)

    tl.store(out_ptr + row_start + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        row_len = x.shape[1]
        BLOCK = 1
        while BLOCK < row_len:
            BLOCK *= 2
        grid = (n_rows,)
        _add_sort_rows_kernel[grid](x, out, row_len, self.scalar, BLOCK=BLOCK)
        return out
