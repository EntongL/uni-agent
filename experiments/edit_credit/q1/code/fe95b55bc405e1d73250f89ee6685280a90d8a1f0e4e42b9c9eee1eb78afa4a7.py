import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr, out_ptr,
    n_rows, dim_size, repeats, dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= n_rows or col >= dim_size:
        return
    idx = row * dim_size + col
    # Gather the repeats elements along dim, masking out-of-range.
    acc = tl.zeros([BLOCK_DIM], dtype=tl.float32)
    for r in range(0, repeats):
        # linear index of x[row, col] repeated `repeats` times along dim
        if dim == 0:
            # row is split into (row // repeats, row % repeats)
            base_row = row // repeats
            within = row % repeats
            if within == r:
                val = tl.load(x_ptr + base_row * dim_size + col)
                acc += val
        else:
            # col is split into (col // repeats, col % repeats)
            base_col = col // repeats
            within = col % repeats
            if within == r:
                val = tl.load(x_ptr + row * dim_size + base_col)
                acc += val
    # nansum: replace NaN with 0 before summing (already summed; NaN in
    # input propagates). Use tl.where to zero NaNs.
    res = tl.where(tl.isnan(acc), 0.0, acc)
    tl.store(out_ptr + idx, res)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        dim_size = shape[self.dim]
        n_rows = x.numel() // dim_size
        out = torch.empty_like(x)
        grid = (n_rows, dim_size)
        _repeat_interleave_nansum_kernel[grid](
            x, out,
            n_rows, dim_size, self.repeats, self.dim,
            BLOCK_DIM=8,
        )
        return out
