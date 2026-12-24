import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_rows_kernel(x_ptr, out_ptr, num_rows, cols, scalar, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    base = row * cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    x = x + scalar
    # selection sort in-register over the row
    result = tl.zeros([BLOCK], dtype=x.dtype)
    remaining = x
    for i in range(0, BLOCK):
        m = tl.min(remaining)
        result = tl.where(offs == i, m, result)
        is_min = (remaining == m)
        first_idx = tl.min(tl.where(is_min, offs, BLOCK))
        remaining = tl.where(offs == first_idx, float('inf'), remaining)
    tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        cols = shape[-1]
        num_rows = x.numel() // cols
        BLOCK = 1
        while BLOCK < cols:
            BLOCK *= 2
        _add_sort_rows_kernel[(num_rows,)](
            x, out, num_rows, cols, self.scalar, BLOCK=BLOCK,
        )
        return out
