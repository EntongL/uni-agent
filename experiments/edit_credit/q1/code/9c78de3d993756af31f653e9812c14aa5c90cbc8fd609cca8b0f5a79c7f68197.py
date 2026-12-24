import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr, out_ptr,
    x_n_rows, x_dim_size,
    repeats, dim,
):
    # one program per element of the input (x)
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= x_n_rows or col >= x_dim_size:
        return
    val = tl.load(x_ptr + row * x_dim_size + col)
    if dim == 0:
        # repeated along dim 0: out[r*repeats + row, col] = val
        base = row * x_dim_size + col
        for r in range(0, repeats):
            tl.store(out_ptr + (r * x_n_rows + row) * x_dim_size + col, val)
    else:
        # repeated along dim 1: out[row, r*x_dim_size + col] = val
        base = row * x_dim_size + col
        for r in range(0, repeats):
            tl.store(out_ptr + (row * repeats + r) * x_dim_size + col, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        x_dim_size = shape[self.dim]
        x_n_rows = x.numel() // x_dim_size
        out_shape = list(shape)
        out_shape[self.dim] = x_dim_size * self.repeats
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        grid = (x_n_rows, x_dim_size)
        _repeat_interleave_nansum_kernel[grid](
            x, out,
            x_n_rows, x_dim_size,
            self.repeats, self.dim,
        )
        return out
