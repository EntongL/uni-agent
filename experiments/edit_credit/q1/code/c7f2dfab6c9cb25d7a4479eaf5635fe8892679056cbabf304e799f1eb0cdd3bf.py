import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    rows, cols,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    x = tl.load(x_ptr + row * cols + tl.arange(0, BLOCK_COLS))
    x_max = tl.max(x)
    e = tl.exp(x - x_max)
    out = e / tl.sum(e)
    # softmax along dim=1, then unsqueeze along dim=1 -> shape (rows, 1, cols)
    tl.store(out_ptr + row * cols + tl.arange(0, BLOCK_COLS), out)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows, 1, cols), device=x.device, dtype=x.dtype)
        BLOCK_COLS = triton.next_power_of_2(cols)
        _softmax_unsqueeze_kernel[(rows,)](
            x, out, rows, cols, BLOCK_COLS=BLOCK_COLS,
        )
        return out
