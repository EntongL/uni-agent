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
    # Bitonic sort network (ascending) over COLS (power of two).
    k = 2
    while k <= COLS:
        j = k // 2
        while j >= 1:
            for block_start in tl.range(0, COLS, k):
                blk = block_start // k
                asc = (blk % 2) == 0
                for i in tl.range(0, j):
                    ia = block_start + i
                    ib = block_start + i + j
                    va = tl.sum(tl.where(offs == ia, x, 0.0))
                    vb = tl.sum(tl.where(offs == ib, x, 0.0))
                    lo = tl.minimum(va, vb)
                    hi = tl.maximum(va, vb)
                    a_val = tl.where(asc, lo, hi)
                    b_val = tl.where(asc, hi, lo)
                    x = tl.where(offs == ia, a_val, x)
                    x = tl.where(offs == ib, b_val, x)
            j = j // 2
        k = k * 2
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
