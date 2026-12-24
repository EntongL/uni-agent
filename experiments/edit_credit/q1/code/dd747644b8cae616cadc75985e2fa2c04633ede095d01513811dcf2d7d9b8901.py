import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsq_all_kernel(x_ptr, out_ptr, rows, R, ROWS_PER: tl.constexpr, RBLK: tl.constexpr):
    """Faithful tl.all-style reduction over the freshly-unsqueezed axis.

    x is the unsqueezed tensor laid out as (rows, R): row-major with R the
    reduced axis (size 1 for the episode's 1-D input / dim=1). For each output
    row we AND-reduce the R truthiness values along axis 1, mirroring
    torch.all(unsqueeze(x, dim), dim). Masked (out-of-range) reduced lanes use
    the AND identity (True) so they do not affect the result.
    """
    r0 = tl.program_id(0) * ROWS_PER
    row = r0 + tl.arange(0, ROWS_PER)
    rc = tl.arange(0, RBLK)
    row_mask = row < rows
    r_mask = rc < R
    mask2d = row_mask[:, None] & r_mask[None, :]
    # x_ptr is (rows, R) contiguous; element (i, j) at i*R + j
    vals = tl.load(x_ptr + row[:, None] * R + rc[None, :], mask=mask2d, other=0)
    truth = (vals != 0)
    # AND-identity for invalid reduced lanes: True -> 1 so min ignores them.
    contrib = tl.where(truth | (~r_mask)[None, :], 1, 0)
    allc = tl.min(contrib, axis=1)
    tl.store(out_ptr + row, allc != 0, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.unsqueeze(x, self.dim)
        R = x.shape[self.dim]
        rows = x.numel() // R
        out_shape = x.shape[:self.dim] + x.shape[self.dim + 1:]
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        if out.numel() == 0:
            return out
        xc = x.reshape(rows, R).contiguous()
        ROWS_PER = 64
        RBLK = triton.next_power_of_2(max(R, 1))
        grid = ((rows + ROWS_PER - 1) // ROWS_PER,)
        _unsq_all_kernel[grid](xc, out, rows, R, ROWS_PER=ROWS_PER, RBLK=RBLK)
        return out
