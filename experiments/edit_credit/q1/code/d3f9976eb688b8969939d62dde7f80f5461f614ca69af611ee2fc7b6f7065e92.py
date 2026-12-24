import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(x_ptr, out_ptr, max_val, shift_amount, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    cols = col * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
    x_max = tl.maximum(x, max_val)
    # roll along dims=input_size (last dim, cols) by shift_amount
    src_col = (cols - shift_amount) % n_cols
    src = tl.load(x_ptr + row * n_cols + src_col, mask=mask, other=0.0)
    src_max = tl.maximum(src, max_val)
    tl.store(out_ptr + row * n_cols + cols, src_max, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK = 32
        grid = (n_rows, tl.cdiv(n_cols, BLOCK))
        _maximum_roll_kernel[grid](
            x, out, self.max_val, self.shift_amount, n_cols,
            BLOCK=BLOCK,
        )
        return out
