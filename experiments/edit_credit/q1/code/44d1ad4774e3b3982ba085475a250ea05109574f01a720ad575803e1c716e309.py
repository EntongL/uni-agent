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
    BLOCK: tl.constexpr,
):
    # One program per diagonal element (row == col == i).
    row = tl.program_id(0)
    if row >= n_diag:
        return

    cols = tl.arange(0, BLOCK)
    mask = cols < width

    x = tl.load(x_ptr + row * width + cols, mask=mask, other=float('-inf'))

    row_max = tl.max(x, axis=0)
    exp = tl.exp(x - row_max)
    denom = tl.sum(exp, axis=0)

    # Diagonal element is column == row.
    x_diag = tl.sum(tl.where(cols == row, x, 0.0), axis=0)

    out = x_diag - row_max - tl.log(denom)
    tl.store(out_ptr + row, out, mask=row < n_diag)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_rows, width = x.shape
        n_diag = min(n_rows, width)
        out = torch.empty((n_diag,), device=x.device, dtype=x.dtype)
        block = max(16, triton.next_power_of_2(width))
        _log_softmax_diag_kernel[(n_diag,)](
            x,
            out,
            n_diag,
            width,
            BLOCK=block,
            num_warps=4,
        )
        return out
