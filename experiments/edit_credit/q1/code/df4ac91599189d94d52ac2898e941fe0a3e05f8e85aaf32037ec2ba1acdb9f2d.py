import math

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

    x and out are contiguous 2-D tensors of shape (n_rows, cols).  A fixed
    grid of 256 programs is launched; each program owns one column (or a set
    of columns when cols < 256) and steps over rows.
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
        # Accumulate along self.dim (0 for this episode).  Move that axis to
        # the front, run a 1-D inclusive cumsum over the flattened leading
        # dimension, subtract 1, then move the axis back.
        x = x.movedim(self.dim, 0)
        x2 = x.view(x.shape[0], -1)
        n_rows = x2.shape[0]
        cols = x2.shape[1]

        out2 = torch.empty_like(x2)

        # Power-of-two tile covering a whole row (no runtime loop in host).
        log2 = math.ceil(math.log2(max(cols, 1)))
        BLOCK_SIZE = 1 << max(log2, 10)

        grid = (256,)
        _cumsum_sub1d_kernel[grid](x2, out2, n_rows, cols, BLOCK_SIZE=BLOCK_SIZE)

        out = out2.view(x.shape)
        if self.dim != 0:
            out = out.movedim(0, self.dim)
        return out
