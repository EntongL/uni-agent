import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    repeat,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    REPEAT: tl.constexpr,
):
    # Each program handles one column of the input.
    col = tl.program_id(0)
    if col >= cols:
        return

    row_idx = tl.arange(0, ROWS)
    x = tl.load(x_ptr + row_idx * cols + col)

    # Selection sort ascending along the row axis (ROWS is small, e.g. 64)
    for i in tl.range(0, ROWS):
        ge_mask = row_idx >= i
        masked = tl.where(ge_mask, x, float('inf'))
        m = tl.min(masked, axis=0)
        eq = (masked == m) & ge_mask
        j = tl.min(tl.where(eq, row_idx, ROWS), axis=0)
        # value currently at position j
        v_j = tl.sum(tl.where(row_idx == j, x, 0.0), axis=0)
        # value at position i (before swap)
        v_i = tl.sum(tl.where(row_idx == i, x, 0.0), axis=0)
        x = tl.where(row_idx == i, m, x)
        x = tl.where(row_idx == j, v_i, x)

    # x is now sorted ascending. Write each row repeated REPEAT times.
    # out_row = r * REPEAT + k
    k = tl.arange(0, REPEAT)
    out_rows = row_idx[:, None] * REPEAT + k[None, :]
    out_vals = tl.broadcast_to(x[:, None], (ROWS, REPEAT))
    tl.store(out_ptr + out_rows * cols + col, out_vals)


def _sort_repeat_interleave(x, repeat):
    rows, cols = x.shape
    out = torch.empty((rows * repeat, cols), dtype=x.dtype, device=x.device)
    grid = (cols,)
    _sort_repeat_interleave_kernel[grid](
        x, out, rows, cols, repeat,
        ROWS=rows, COLS=cols, REPEAT=repeat,
        num_warps=4,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        return _sort_repeat_interleave(x, self.repeat_interleave_dimensions)
