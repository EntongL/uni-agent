import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(
    x_ptr,
    out_ptr,
    batch,
    width,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    exp = tl.exp(x_shifted)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = x_shifted - tl.log(sum_exp)
    # diagonal element is at column == row
    diag = tl.sum(tl.where(cols == row, log_softmax, 0.0), axis=0)
    tl.store(out_ptr + row, diag)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, width = x.shape
        out = torch.empty(batch, device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(max(width, 1))
        _log_softmax_diag_kernel[(batch,)](
            x,
            out,
            batch,
            width,
            BLOCK_W=BLOCK_W,
            num_warps=1,
        )
        return out
