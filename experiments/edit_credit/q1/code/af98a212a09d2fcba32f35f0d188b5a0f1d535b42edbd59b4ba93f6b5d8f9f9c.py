import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(x_ptr, out_ptr, rows, cols, max_val, shift, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # source column in x for output column (col): roll by shift along last dim
    # out[col] = x[(col - shift) mod cols]
    src_col = (col - shift) % cols
    idx = row * cols + src_col
    val = tl.load(x_ptr + idx)
    result = tl.maximum(val, max_val)
    out_idx = row * cols + col
    tl.store(out_ptr + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape[0], x.shape[1]
        grid = (rows, cols)
        _maximum_roll_kernel[grid](
            x, out, rows, cols, self.max_val, self.shift_amount,
            BLOCK=1,
        )
        return out
