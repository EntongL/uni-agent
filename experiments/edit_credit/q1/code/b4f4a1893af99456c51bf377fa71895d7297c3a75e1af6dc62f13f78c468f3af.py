import torch
import triton
import triton.language as tl


@triton.jit
def _max_roll_kernel(X, OUT,
                     max_val, shift_amount,
                     n_rows, n_cols,
                     BLOCK_SIZE: tl.constexpr):
    # Each program handles a tile of output columns in one row.
    # torch.roll(x, shifts=s, dims=1): out[r, o] = x_max[r, (o + s) % n_cols]
    row = tl.program_id(0)
    col = tl.program_id(1)

    offs = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    src = (offs + shift_amount) % n_cols
    x = tl.load(X + row * n_cols + src, mask=mask)
    x_max = tl.maximum(x, max_val)

    tl.store(OUT + row * n_cols + offs, x_max, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty_like(x)

        BLOCK_SIZE = 64
        n_col_blocks = triton.cdiv(n_cols, BLOCK_SIZE)
        grid = (n_rows, n_col_blocks)
        _max_roll_kernel[grid](
            x, out,
            self.max_val, self.shift_amount,
            n_rows, n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
