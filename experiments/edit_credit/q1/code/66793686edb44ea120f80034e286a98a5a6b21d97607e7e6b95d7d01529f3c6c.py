import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    base = row * COLS
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    x = x + scalar
    for i in range(0, COLS):
        xi = tl.sum(tl.where(offs == i, x, 0.0), 0)
        less = tl.sum(tl.where((x < xi) & mask, 1, 0), 0)
        equal_before = tl.sum(tl.where((x == xi) & (offs < i) & mask, 1, 0), 0)
        rank = less + equal_before
        tl.store(out_ptr + base + rank, xi)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = triton.next_power_of_2(cols)
        _add_sort_kernel[(rows,)](x, out, self.scalar, cols, BLOCK=BLOCK)
        return out
