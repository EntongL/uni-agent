import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_row_kernel(X, Out, ROW_LEN, scalar, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < ROW_LEN
    base = row * ROW_LEN
    vals = tl.load(X + base + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Selection sort, fully unrolled at compile time via static_range.
    # At step i, find the current minimum of the unsorted remainder and place it
    # at position i; mark the consumed slot as +inf so it is not re-selected.
    result = tl.zeros([BLOCK], dtype=vals.dtype)
    remaining = vals
    for i in tl.static_range(0, BLOCK):
        idx = tl.argmin(remaining, axis=0)
        val = tl.sum(tl.where(offs == idx, remaining, 0.0))
        result = tl.where(offs == i, val, result)
        remaining = tl.where(offs == idx, float('inf'), remaining)
    tl.store(Out + base + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        row_len = shape[-1]
        rows = x.numel() // row_len
        block = max(16, triton.next_power_of_2(row_len))
        _add_sort_row_kernel[(rows,)](
            x, out, row_len, self.scalar, BLOCK=block,
        )
        return out
