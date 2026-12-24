import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    width,
    BLOCK: tl.constexpr,
):
    # Fixed grid of 256 programs; loop rows with tl.num_programs(0).
    n_progs = tl.num_programs(0)
    for row in range(tl.program_id(0), n_rows, n_progs):
        cols = tl.arange(0, BLOCK)
        mask = cols < width

        x = tl.load(x_ptr + row * width + cols, mask=mask, other=float('-inf'))

        row_max = tl.max(x, axis=0)
        exp = tl.exp(x - row_max)
        denom = tl.sum(exp, axis=0)

        # Diagonal entry: the element at column == row.
        x_diag = tl.sum(tl.where(cols == row, x, 0.0), axis=0)

        out = x_diag - row_max - tl.log(denom)
        tl.store(out_ptr + row, out, mask=(row < n_rows) & (row < width))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_rows, width = x.shape
        out = torch.empty((width,), device=x.device, dtype=x.dtype)
        block = max(16, triton.next_power_of_2(width))
        grid = (256,)
        _log_softmax_diag_kernel[grid](
            x,
            out,
            n_rows,
            width,
            BLOCK=block,
            num_warps=4,
        )
        return out
