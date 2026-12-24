import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_rows_kernel(x_ptr, out_ptr, cols, scalar, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    base = row * cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    x = x + scalar
    y = tl.sort(x)
    tl.store(out_ptr + base + offs, y, mask=mask)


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
            x, out, cols, self.scalar, BLOCK=BLOCK,
        )
        return out
