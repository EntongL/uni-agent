import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(x_ptr, out_ptr, size0, size1, max_val, shift_amount):
    # x is 2D: [size0, size1]
    # dim being rolled is input_size (0)
    row = tl.program_id(0)
    col = tl.program_id(1)
    # source row: roll by shift_amount along dim 0
    # out[i] = x[(i - shift) % size0]
    src_row = (row - shift_amount) % size0
    val = tl.load(x_ptr + src_row * size1 + col)
    result = tl.maximum(val, max_val)
    tl.store(out_ptr + row * size1 + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        size0, size1 = x.shape[0], x.shape[1]
        grid = (size0, size1)
        _maximum_roll_kernel[grid](
            x, out, size0, size1, self.max_val, self.shift_amount
        )
        return out
