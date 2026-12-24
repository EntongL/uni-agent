import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(x_ptr, out_ptr, max_val, shift_amount, input_size,
                          n_elements, BLOCK: tl.constexpr):
    # x is 2D: (input_size, cols). We flatten and process.
    # Actually input_size is the dim to roll along (dim 0 here, size=16).
    # x shape: (16, 32). Roll along dim 0 by shift_amount.
    # out[i, j] = max(x[(i - shift) % 16, j], max_val)
    # Wait: torch.roll(x, shifts=s, dims=d) -> out[i] = x[(i - s) % size]
    # So out[i, j] = x[(i - shift_amount) % input_size, j]
    # Then maximum with max_val.
    pid = tl.program_id(0)
    # Each program handles one row (input_size rows total)
    # But we need to handle columns. Let's do one program per row.
    row = pid
    cols = x_ptr.shape[1]  # 32
    # source row in x
    src_row = (row - shift_amount) % input_size
    # load the source row
    col_offsets = tl.arange(0, BLOCK)
    mask = col_offsets < cols
    src_vals = tl.load(x_ptr + src_row * cols + col_offsets, mask=mask, other=0.0)
    result = tl.maximum(src_vals, max_val)
    tl.store(out_ptr + row * cols + col_offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.shape[0]
        cols = x.shape[1]
        BLOCK = triton.next_power_of_2(cols)
        _maximum_roll_kernel[(rows,)](
            x, out, self.max_val, self.shift_amount, self.input_size,
            x.numel(), BLOCK=BLOCK,
        )
        return out
