import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr, out_ptr,
    n_rows, dim_size, repeats, dim,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= n_rows or col >= dim_size:
        return
    idx = row * dim_size + col
    acc = tl.zeros([1], dtype=tl.float32)
    for r in range(0, repeats):
        if dim == 0:
            base_row = row // repeats
            within = row % repeats
            if within == r:
                val = tl.load(x_ptr + base_row * dim_size + col)
                acc += val
        else:
            base_col = col // repeats
            within = col % repeats
            if within == r:
                val = tl.load(x_ptr + row * dim_size + base_col)
                acc += val
    tl.store(out_ptr + idx, tl.sum(acc))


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
        )
        return out
