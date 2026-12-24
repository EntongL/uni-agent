import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_count_nonzero_kernel(x, out, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x + row * COLS
    count = 0
    for start in range(0, COLS, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < COLS
        vals = tl.load(base + offsets, mask=mask)
        t = tl.math.tanh(vals)
        count += tl.sum((t != 0).to(tl.int32), 0)
    tl.store(out + row, count)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        ROWS, COLS = x.shape
        out = torch.empty(ROWS, device=x.device, dtype=torch.int64)
        _tanh_count_nonzero_kernel[(ROWS,)](x, out, ROWS, COLS, BLOCK_SIZE=128)
        return out
