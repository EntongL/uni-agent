import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, Y, N, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, vals + scalar, mask=mask)


@triton.jit
def _sort_rows_kernel(Y, Out, ROWS, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * COLS
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    vals = tl.load(Y + base + offs, mask=mask, other=float('inf'))
    sorted_vals = tl.sort(vals, descending=False)
    tl.store(Out + base + offs, sorted_vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        y = torch.empty_like(x)
        out = torch.empty_like(x)
        cols = x.shape[-1]
        rows = x.shape[0]
        add_block = 256
        add_grid = ((n + add_block - 1) // add_block,)
        _add_kernel[add_grid](x, y, n, self.scalar, BLOCK=add_block)
        sort_block = triton.next_power_of_2(cols)
        sort_grid = (rows,)
        _sort_rows_kernel[sort_grid](y, out, rows, cols, BLOCK=sort_block)
        return out
