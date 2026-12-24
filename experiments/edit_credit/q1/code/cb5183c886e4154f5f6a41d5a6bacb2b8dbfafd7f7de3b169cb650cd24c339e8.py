import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(
    x_ptr,
    out_ptr,
    diag_len,
    width,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    row_mask = row < diag_len
    cols = tl.arange(0, BLOCK_W)
    col_mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=row_mask[:, None] & col_mask[None, :], other=float('-inf'))
    x_max = tl.max(x, axis=1)
    x_shifted = x - x_max[:, None]
    exp = tl.exp(x_shifted)
    sum_exp = tl.sum(exp, axis=1)
    log_softmax = x_shifted - tl.log(sum_exp)[:, None]
    diag = tl.sum(tl.where(cols[None, :] == row[:, None], log_softmax, 0.0), axis=1)
    tl.store(out_ptr + row, diag, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, width = x.shape
        diag_len = min(batch, width)
        out = torch.empty(diag_len, device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(max(width, 1))
        _log_softmax_diag_kernel[(diag_len,)](
            x,
            out,
            diag_len,
            width,
            BLOCK_W=BLOCK_W,
            num_warps=1,
        )
        return out
