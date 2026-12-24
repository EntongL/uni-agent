import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(x_ptr, out_ptr, n_elements, max_val, shift_amount,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements in the last dim (input_size dim)
    # x is 2D: (rows, cols). roll along last dim (dims=input_size=1)
    # We handle the whole tensor as flattened but roll is along last dim.
    # Simpler: treat as 2D, each program handles one row.
    # Actually let's just do elementwise with proper indexing.
    # x shape: (16, 32), roll along dim 1 (last dim), shift=-2
    # out[i][j] = max(x[i][(j - shift) % cols], max_val)
    # We need cols. Pass it as a parameter.
    pass


@triton.jit
def _maximum_roll_kernel_2d(x_ptr, out_ptr, rows, cols, max_val, shift_amount,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row
    row = pid
    cols_mask = tl.arange(0, BLOCK) < cols
    # source index: out[j] = x[(j - shift) % cols]
    src_idx = (tl.arange(0, BLOCK) - shift_amount) % cols
    src_idx = tl.where(cols_mask, src_idx, 0)
    x_vals = tl.load(x_ptr + row * cols + src_idx, mask=cols_mask, other=0.0)
    result = tl.maximum(x_vals, max_val)
    tl.store(out_ptr + row * cols + tl.arange(0, BLOCK), result, mask=cols_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = triton.next_power_of_2(cols)
        _maximum_roll_kernel_2d[(rows,)](
            x, out, rows, cols, self.max_val, self.shift_amount,
            BLOCK=BLOCK,
        )
        return out
