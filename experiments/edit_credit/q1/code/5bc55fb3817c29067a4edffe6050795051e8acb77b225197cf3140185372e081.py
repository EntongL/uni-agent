import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, Scalar, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    x = tl.load(X + row * COLS + offs, mask=mask, other=0.0)
    x = x + Scalar
    # zero out masked lanes so they do not pollute the sort,
    # then bring them back to +inf so they sort to the end
    x = tl.where(mask, x, float('inf'))
    x = tl.sort(x)
    tl.store(Out + row * COLS + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        block = 1
        while block < cols:
            block *= 2
        _add_sort_kernel[(rows,)](x, out, self.scalar, cols, BLOCK=block)
        return out
