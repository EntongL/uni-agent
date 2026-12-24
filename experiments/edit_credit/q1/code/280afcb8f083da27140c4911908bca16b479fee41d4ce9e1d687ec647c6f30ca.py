import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(
    x_ptr, y_ptr, out_ptr, repeat_times, size_per_col, cols_total,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one column (channel) of y, loops over rows
    pid = tl.program_id(0)  # 0..cols_total-1
    # x column index: for repeat_interleave along dim=1,
    # y column j comes from x column j // repeat_times
    x_col = pid // repeat_times
    # x is (batch, channels, height, width), size_per_col = height*width
    # x offset for column x_col: x_col * size_per_col
    x_base = x_col * size_per_col
    # y offset for column pid: pid * size_per_col
    y_base = pid * size_per_col
    # Loop over the size_per_col elements in tiles of BLOCK_SIZE
    for offset in range(0, size_per_col, BLOCK_SIZE):
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < size_per_col
        x_val = tl.load(x_ptr + x_base + idx, mask=mask)
        y_val = tl.load(y_ptr + y_base + idx, mask=mask)
        result = tl.maximum(x_val, y_val)
        tl.store(out_ptr + y_base + idx, result, mask=mask)


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, y_ptr, repeat_times, cols_total,
):
    # Alternative: handle the full output in a 2D grid
    # This is a fallback, not used by default
    pass


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        # x: (batch, channels, height, width)
        # y: (batch, channels * repeat_times, height, width)
        # Result: (batch, channels * repeat_times, height, width)
        batch, channels, height, width = x.shape
        size_per_col = height * width  # elements per channel column
        cols_total = y.shape[1]  # channels * repeat_times

        out = torch.empty_like(y)

        # Launch one program per column of y
        grid = (cols_total,)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out,
            self.repeat_times,
            size_per_col,
            cols_total,
            BLOCK_SIZE=4096,
        )
        return out
