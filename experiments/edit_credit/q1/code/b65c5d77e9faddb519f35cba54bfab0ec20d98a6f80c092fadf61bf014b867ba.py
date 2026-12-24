import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, Scalar, ROWS, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    x = tl.load(X + row * COLS + offs, mask=mask, other=float('inf')) + Scalar
    x = tl.sort(x)
    tl.store(Out + row * COLS + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        block = 16
        while block < cols:
            block *= 2
        _add_sort_kernel[(rows,)](x, out, self.scalar, rows, cols, BLOCK=block)
        return out
