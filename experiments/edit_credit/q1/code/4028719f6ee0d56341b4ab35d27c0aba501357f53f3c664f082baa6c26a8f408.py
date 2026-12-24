import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, COLS, scalar, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * COLS
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    vals = tl.load(X + base + offs, mask=mask, other=float('inf')) + scalar
    sorted_vals = tl.sort(vals, descending=False)
    tl.store(Out + base + offs, sorted_vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        cols = x.shape[-1]
        rows = x.shape[0]
        grid = (rows,)
        BLOCK = triton.next_power_of_2(cols)
        _add_sort_kernel[grid](x, out, cols, self.scalar, BLOCK=BLOCK)
        return out
