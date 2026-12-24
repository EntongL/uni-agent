import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_rows_kernel(x_ptr, out_ptr, rows, cols, scalar, COLS: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, COLS)
    mask = offs < cols
    base = row * cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # Selection sort along the row (last dimension).
    for i in tl.range(0, COLS):
        active = (offs >= i)
        cand = tl.where(active, x, float('inf'))
        minval = tl.min(cand)
        is_min = (cand == minval) & active
        min_idx = tl.min(tl.where(is_min, offs, COLS))
        vi = tl.sum(tl.where(offs == i, x, 0.0))
        x = tl.where(offs == i, minval, x)
        x = tl.where(offs == min_idx, vi, x)
    tl.store(out_ptr + base + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        cols = shape[-1]
        rows = x.numel() // cols
        COLS = max(16, triton.next_power_of_2(cols))
        _add_sort_rows_kernel[(rows,)](x, out, rows, cols, float(self.scalar), COLS=COLS)
        return out
