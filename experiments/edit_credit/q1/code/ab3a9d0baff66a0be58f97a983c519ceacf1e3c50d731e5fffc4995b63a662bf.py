import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1d_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Inclusive cumsum along dim=0 (rows) for each column, then subtract 1.

    A fixed grid of 256 programs is launched; each program owns one column
    (or a set of columns when cols < 256) and loops over tiles of rows.
    """
    pid = tl.program_id(0)
    pid = pid % cols
    cols_per_prog = (n_rows + 255) // 256

    for r in range(pid, n_rows, cols_per_prog):
        base = r * cols + pid
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < cols
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        c = tl.cumsum(vals, axis=0) - 1
        tl.store(out_ptr + base + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        if x.dim() == 0:
            out.copy_(x - 1)
            return out

        # The reference operator accumulates along self.dim (0 for this
        # episode).  Move that axis to the front, run a 1-D inclusive cumsum
        # over the flattened leading dimension, then subtract 1.
        if self.dim != 0:
            x = x.movedim(self.dim, 0)
        n_rows = x.shape[0]
        cols = x.numel() // n_rows
        out_flat = out.movedim(self.dim, 0) if self.dim != 0 else out

        BLOCK_SIZE = 1024
        while BLOCK_SIZE < cols:
            BLOCK_SIZE *= 2
        if cols <= 1024:
            BLOCK_SIZE = 1024

        grid = (256,)
        _cumsum_sub1d_kernel[grid](x, out_flat, n_rows, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
