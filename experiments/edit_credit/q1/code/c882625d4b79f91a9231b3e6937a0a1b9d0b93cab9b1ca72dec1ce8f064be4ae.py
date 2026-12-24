import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(x_ptr, out_ptr, max_val, shift_amount, dim_size,
                         total_elements, BLOCK: tl.constexpr):
    # x is 2D: (rows, dim_size). input_size=1 means roll along dim 1.
    # Each program handles one row.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim_size
    # Load x[row, cols]
    x_vals = tl.load(x_ptr + row * dim_size + cols, mask=mask, other=0.0)
    # torch.maximum(x, full_like(x, max_val))
    x_max = tl.maximum(x_vals, max_val)
    # torch.roll along dim 1 by shift_amount:
    # out[row, j] = x_max[row, (j - shift_amount) % dim_size]
    src_cols = (cols - shift_amount) % dim_size
    # We need to gather from x_max at src_cols. Since x_max is computed
    # for the current row, we can reload from x_ptr at src_cols.
    # But x_max = maximum(x, max_val), so:
    # out[row, j] = maximum(x[row, (j - shift) % dim], max_val)
    src_vals = tl.load(x_ptr + row * dim_size + src_cols, mask=mask, other=0.0)
    result = tl.maximum(src_vals, max_val)
    tl.store(out_ptr + row * dim_size + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        rows, dim_size = x.shape
        BLOCK = triton.next_power_of_2(dim_size)
        grid = (rows,)
        _maximum_roll_kernel[grid](
            x, out, self.max_val, self.shift_amount, dim_size,
            rows * dim_size, BLOCK=BLOCK,
        )
        return out
