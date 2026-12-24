import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, rows, cols, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_ROWS
    row_end = tl.minimum(row_start + BLOCK_ROWS, rows)
    acc = tl.full([BLOCK_COLS], float('inf'), dtype=tl.float32)
    for r in range(row_start, row_end):
        col_offsets = tl.arange(0, BLOCK_COLS)
        mask = col_offsets < cols
        vals = tl.load(x_ptr + r * cols + col_offsets, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, vals)
    col_offsets = tl.arange(0, BLOCK_COLS)
    mask = col_offsets < cols
    result = acc * acc
    tl.store(out_ptr + col_offsets, result, mask=mask)


def _launch(x, out, rows, cols):
    BLOCK_COLS = triton.next_power_of_2(cols)
    BLOCK_ROWS = 8
    grid = (triton.cdiv(rows, BLOCK_ROWS),)
    _min_mul_kernel[grid](x, out, rows, cols, BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = shape[0]
        cols = shape[1]
        for s in shape[2:]:
            cols *= s
        out = torch.empty((cols,), dtype=x.dtype, device=x.device)
        _launch(x, out, rows, cols)
        return out
