import torch
import triton
import triton.language as tl


@triton.jit
def _argmin_kernel(x, out, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x + row * COLS
    block_idx = tl.arange(0, BLOCK_SIZE)
    mask = block_idx < COLS
    vals = tl.load(base + block_idx, mask=mask)
    # argmin: index of minimum value; ties go to lowest index (matches torch.argmin)
    min_val = tl.min(vals)
    # find first index where vals == min_val
    eq = (vals == min_val) & mask
    # use argmin over -val? simpler: minimum index of matching bits
    idx_first = tl.min(tl.where(eq, block_idx, COLS))
    tl.store(out + row, idx_first)


@triton.jit
def _cumsum_kernel(x, out, ROWS, COLS, BLOCK_ROWS: tl.constexpr):
    col = tl.program_id(0)
    row_idx = tl.arange(0, BLOCK_ROWS)
    mask = row_idx < ROWS
    vals = tl.load(x + row_idx * COLS + col, mask=mask)
    cs = tl.cumsum(vals)
    tl.store(out + row_idx * COLS + col, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.ROWS = input_size[0]
        self.COLS = input_size[1]

    def forward(self, x):
        ROWS = self.ROWS
        COLS = self.COLS
        argmin_out = torch.empty((ROWS,), device=x.device, dtype=torch.int64)
        cumsum_out = torch.empty((ROWS, COLS), device=x.device, dtype=x.dtype)

        _argmin_kernel[(ROWS,)](x, argmin_out, ROWS, COLS, BLOCK_SIZE=triton.next_power_of_2(COLS))
        _cumsum_kernel[(COLS,)](x, cumsum_out, ROWS, COLS, BLOCK_ROWS=triton.next_power_of_2(ROWS))
        return argmin_out, cumsum_out
