import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, rows, cols, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.full([BLOCK_COLS], float('inf'), dtype=tl.float32)
    for c in range(0, cols, BLOCK_COLS):
        col_offsets = c + tl.arange(0, BLOCK_COLS)
        mask = col_offsets < cols
        vals = tl.load(x_ptr + pid * cols + col_offsets, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, vals)
    col_offsets = tl.arange(0, BLOCK_COLS)
    mask = col_offsets < cols
    result = acc * acc
    tl.store(out_ptr + pid * cols + col_offsets, result, mask=mask)


def _launch(x, out, rows, cols):
    BLOCK_COLS = triton.next_power_of_2(cols)
    grid = (rows,)
    _min_mul_kernel[grid](x, out, rows, cols, BLOCK_COLS=BLOCK_COLS)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = shape[0]
        cols = 1
        for s in shape[1:]:
            cols *= s
        out = torch.empty((rows, cols), dtype=x.dtype, device=x.device)
        _launch(x, out, rows, cols)
        return out
