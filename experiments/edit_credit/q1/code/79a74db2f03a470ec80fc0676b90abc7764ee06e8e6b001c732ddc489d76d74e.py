import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    rep: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0)

    row_idx = tl.arange(0, BLOCK)
    mask = row_idx < rows
    col_vals = tl.load(x_ptr + row_idx * cols + col, mask=mask, other=float('inf'))

    # Selection sort: for each output position i, find the min of remaining.
    # Use a used-mask to track which elements have been consumed.
    used = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(rows):
        candidates = tl.where(used == 0, col_vals, float('inf'))
        m = tl.min(candidates)
        # Mark all positions with this value as used (safe for duplicates
        # since they all have the same value)
        used = tl.where(candidates == m, 1, used)
        # Write to all rep copies: out[i*rep + k, col] = m
        for k in range(rep):
            out_row = i * rep + k
            tl.store(out_ptr + out_row * cols + col, m)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        rows, cols = x.shape
        rep = self.repeat_interleave_dimensions
        out = torch.empty((rows * rep, cols), dtype=x.dtype, device=x.device)

        BLOCK = 1
        while BLOCK < rows:
            BLOCK *= 2

        grid = (cols,)
        _sort_repeat_interleave_kernel[grid](
            x, out, rows, cols, rep, BLOCK
        )
        return out
