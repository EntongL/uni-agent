import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_max_and_kernel(
    x_ptr, out_ptr,
    rows, cols,
    threshold1, threshold2,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < cols
    # gather column across rows
    row_offs = tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + row_offs * cols + offs, mask=(row_offs < rows) & mask, other=float('-inf'))
    result = tl.max(vals, axis=0)
    # mask1 uses the last row's value? Reference: mask1 = logical_or(x >= t1, x <= t2) over full x (64,1024)
    # result = max over dim=0 -> shape (1024,)
    # logical_and(mask1, result): mask1 is (64,1024), result is (1024,) -> broadcast to (64,1024)
    # So output shape is (64,1024). Each output[i,j] = mask1[i,j] & (max over rows of x[:,j])
    # We need per-element mask1, so compute per (row,col).
    # Recompute: for each row, mask1[row, col]
    x_vals = tl.load(x_ptr + row_offs * cols + offs, mask=(row_offs < rows) & mask, other=0.0)
    m1 = tl.logical_or(x_vals >= threshold1, x_vals <= threshold2)
    out = tl.logical_and(m1, result[None, :])
    tl.store(out_ptr + row_offs * cols + offs, out, mask=(row_offs < rows) & mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, threshold1, threshold2):
        super(ModelNew, self).__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty_like(x)
        BLOCK = 64
        grid = (triton.cdiv(cols, BLOCK),)
        _logical_or_max_and_kernel[grid](
            x, out, rows, cols,
            self.threshold1, self.threshold2,
            BLOCK=BLOCK,
        )
        return out
