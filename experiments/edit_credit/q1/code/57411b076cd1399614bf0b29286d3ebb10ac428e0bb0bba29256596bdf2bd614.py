import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    n_rows, n_cols,
    BLOCK: tl.constexpr,
):
    # x is [n_rows, n_cols] (flattened)
    # mean over dim 1: for each row, average across all columns
    # result shape: [n_rows]
    row = tl.program_id(0)
    if row >= n_rows:
        return
    total = tl.zeros((), dtype=tl.float32)
    for c in range(0, n_cols, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        mask = cols < n_cols
        vals = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
        total += tl.sum(vals)
    result = total / n_cols
    result = result + tl.load(mean_ptr)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        # x: [batch, channels, height, width]
        # flatten -> [batch, channels*height*width]
        # mean over dim 1 -> [batch]
        n_rows = x.shape[0]
        n_cols = x.numel() // n_rows
        out = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        grid = (n_rows,)
        _flatten_mean_kernel[grid](x, out, self.mean, n_rows, n_cols, BLOCK=256)
        return out
