import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_rows_kernel(x_ptr, out_ptr, scalar, rows, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * cols
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    x = x + scalar
    for i in range(0, cols):
        m = tl.min(x)
        tl.store(out_ptr + base + i, m)
        x = tl.where(x == m, float('inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = shape[0]
        cols = shape[1]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(cols)
        _add_sort_rows_kernel[(rows,)](x, out, self.scalar, rows, cols, BLOCK=BLOCK)
        return out
