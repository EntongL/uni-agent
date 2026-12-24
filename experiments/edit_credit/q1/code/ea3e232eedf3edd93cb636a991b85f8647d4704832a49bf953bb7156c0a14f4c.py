import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(
    x_ptr,
    out_ptr,
    n_diag,
    width,
    stride_row,
    BLOCK: tl.constexpr,
):
    # One program per diagonal element: compute log_softmax along dim=1 and
    # store the diagonal element x[r, r] -> out[r].
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for row in range(pid, n_diag, npg):
        row_start = row * stride_row
        # Load the full row (width is small, single tile is enough).
        cols = tl.arange(0, BLOCK)
        mask = cols < width
        vals = tl.load(x_ptr + row_start + cols, mask=mask, other=float("-inf"))
        row_max = tl.max(vals, axis=0)
        shifted = vals - row_max
        exp = tl.exp(shifted)
        log_sum = tl.log(tl.sum(exp, axis=0))
        # diagonal element is column == row
        diag = tl.max(tl.where(cols == row, shifted, float("-inf")), axis=0)
        tl.store(out_ptr + row, diag - log_sum)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_rows, width = x.shape
        n = min(n_rows, width)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        if n == 0:
            return out
        BLOCK = 128
        while BLOCK < width:
            BLOCK *= 2
        grid = (256,)
        _log_softmax_diag_kernel[grid](
            x, out, n, width, x.stride(0), BLOCK=BLOCK
        )
        return out
