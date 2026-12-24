import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, rows, cols, scalar, R: tl.constexpr, C: tl.constexpr):
    # 2D block of shape [R, C]; load, add scalar, sort each row via comparison network
    r_offs = tl.arange(0, R)
    c_offs = tl.arange(0, C)
    r_mask = r_offs < rows
    c_mask = c_offs < cols
    ptrs = x_ptr + r_offs[:, None] * cols + c_offs[None, :]
    mask = r_mask[:, None] & c_mask[None, :]
    x = tl.load(ptrs, mask=mask, other=float('inf'))
    x = x + scalar
    # sort each row using a bitonic/selection comparison over C lanes
    # iterative selection sort along the column axis
    y = x
    for i in tl.range(0, C):
        # find min of y across columns for each row
        m = tl.min(y, axis=1)  # shape [R]
        # column index of first min per row
        eq = (y == m[:, None])
        idx = tl.min(tl.where(eq, c_offs[None, :], C), axis=1)  # shape [R]
        # write m into column i, clear the consumed element
        place = (c_offs[None, :] == i)
        consume = (c_offs[None, :] == idx[:, None])
        y = tl.where(place, m[:, None], y)
        y = tl.where(consume, float('inf'), y)
    tl.store(out_ptr + r_offs[:, None] * cols + c_offs[None, :], y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape[0], x.shape[1]
        R = max(1, rows)
        C = max(1, cols)
        _add_sort_kernel[(1,)](
            x, out, rows, cols, self.scalar, R=R, C=C,
        )
        return out
