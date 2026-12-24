import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    repeats,
    out_rows,
    out_cols,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # Compute the reference op exactly:
    #   y = repeat_interleave(x, repeats, dim=0)   # shape (rows*repeats, cols)
    #   out = nansum(y, dim=0)                      # shape (cols,)
    # Each output column j is the sum over the repeated rows, treating NaN as 0.
    # out[j] = sum over r in [0, rows) of repeats * x[r, j]  (NaNs -> 0)
    j = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for r in range(0, rows):
        v = tl.load(x_ptr + r * cols + j)
        acc += tl.where(v != v, 0.0, v)
    tl.store(out_ptr + j, acc * repeats)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape[0], x.shape[1]
        out = torch.empty(cols, dtype=x.dtype, device=x.device)
        grid = (cols,)
        _repeat_interleave_nansum_kernel[grid](
            x, out, rows, cols, self.repeats,
            BLOCK_ROWS=1, BLOCK_COLS=1,
        )
        return out
