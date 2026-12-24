import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr, out_ptr,
    x_n_rows, x_dim_size, out_n_rows, out_dim_size,
    repeats, dim,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= out_n_rows or col >= out_dim_size:
        return
    if dim == 0:
        base_row = row // repeats
        base_col = col
        within = row % repeats
    else:
        base_row = row
        base_col = col // repeats
        within = col % repeats
    if within == 0:
        val = tl.load(x_ptr + base_row * x_dim_size + base_col)
        tl.store(out_ptr + row * out_dim_size + col, val)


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
        out_dim_size = out_shape[self.dim]
        out_n_rows = out.numel() // out_dim_size
        grid = (out_n_rows, out_dim_size)
        _repeat_interleave_nansum_kernel[grid](
            x, out,
            x_n_rows, x_dim_size, out_n_rows, out_dim_size,
            self.repeats, self.dim,
        )
        return out
