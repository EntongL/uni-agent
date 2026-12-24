import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(
    X, Y,
    n_in_cols,
    row_stride_in, row_stride_out,
    repeat_times,
    n_out_rows,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    # Grid: (num_out_row_blocks, num_in_col_blocks)
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    out_row0 = pid_row * BLOCK_OUT
    in_col0 = pid_col * BLOCK_IN

    in_col_offs = in_col0 + tl.arange(0, BLOCK_IN)
    in_col_mask = in_col_offs < n_in_cols

    for r in tl.range(0, BLOCK_OUT):
        out_row = out_row0 + r
        if out_row < n_out_rows:
            in_row = out_row // repeat_times
            x_ptr = X + in_row * row_stride_in + in_col_offs
            val = tl.load(x_ptr, mask=in_col_mask)
            val = tl.maximum(val, 0.0)
            y_ptr = Y + out_row * row_stride_out + in_col_offs
            tl.store(y_ptr, val, mask=in_col_mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        rt = self.repeat_times
        x = x.contiguous()
        n_in_rows, n_in_cols = x.shape
        n_out_rows = n_in_rows * rt

        y = torch.empty((n_out_rows, n_in_cols), dtype=x.dtype, device=x.device)

        BLOCK_IN = triton.next_power_of_2(n_in_cols)
        BLOCK_OUT = 4

        grid = (triton.cdiv(n_out_rows, BLOCK_OUT), triton.cdiv(n_in_cols, BLOCK_IN))

        _repeat_interleave_relu_kernel[(grid)](
            x, y,
            n_in_cols,
            x.stride(0), y.stride(0),
            rt,
            n_out_rows,
            BLOCK_IN=BLOCK_IN,
            BLOCK_OUT=BLOCK_OUT,
        )
        return y


# Reference entry metadata (mirrors reference.py)
batch_size = 16
input_size = 256
repeat_times = 3


def get_inputs():
    return [torch.randn(batch_size, input_size)]


def get_init_inputs():
    return [repeat_times]
