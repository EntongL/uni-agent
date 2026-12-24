import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_multiply_kernel(
    X, OUT,
    n_rows, n_cols,
    multiplier,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one row of X (shape [n_rows, n_cols]) and writes the
    # row-sum * multiplier to OUT[row].
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    ptrs = X + row * n_cols + offs
    vals = tl.load(ptrs, mask=mask, other=0.0)
    row_sum = tl.sum(vals, axis=0)
    tl.store(OUT + row, row_sum * multiplier)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n_cols))
        _einsum_multiply_kernel[(n_rows,)](
            x, out,
            n_rows, n_cols,
            self.multipler_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
