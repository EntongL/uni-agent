import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    BLK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    result = e / denom
    # unsqueeze along dim 1: out[row, 0, col]
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        n_rows = shape[0]
        n_cols = shape[1]
        out = torch.empty((n_rows, 1, n_cols), dtype=x.dtype, device=x.device)
        BLK = 16
        grid = (n_rows,)
        _softmax_unsqueeze_kernel[grid](
            x, out, n_rows, n_cols, BLK=BLK,
        )
        return out
