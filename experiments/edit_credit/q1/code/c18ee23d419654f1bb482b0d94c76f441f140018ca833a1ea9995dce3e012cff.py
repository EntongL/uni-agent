import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_roll_kernel(X, OUT,
                         n_rows, n_cols,
                         max_val, shift_amount,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1)
    offs = col0 * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(X + row * n_cols + offs, mask=mask)
    y = tl.maximum(x, max_val)
    # torch.roll(out, shifts=shift, dims=1): out[(row+shift)%n] = in[row]
    out_row = (row + shift_amount) % n_rows
    tl.store(OUT + out_row * n_cols + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, max_val, shift_amount):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (n_rows, triton.cdiv(n_cols, BLOCK))
        _maximum_roll_kernel[grid](
            x, out,
            n_rows, n_cols,
            self.max_val, self.shift_amount,
            BLOCK=BLOCK,
        )
        return out
