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
    # x is [n_rows, n_cols]; flatten -> [n_rows*n_cols]
    # mean over dim 1 of the flattened 2-D tensor [n_rows, n_cols]
    # result shape: [n_cols]
    col = tl.program_id(0)
    if col >= n_cols:
        return
    total = tl.zeros((), dtype=tl.float32)
    for r in range(0, n_rows):
        total += tl.load(x_ptr + r * n_cols + col)
    result = total / n_rows
    result = result + tl.load(mean_ptr)
    tl.store(out_ptr + col, result)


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
        grid = (n_cols,)
        _flatten_mean_kernel[grid](x, out, self.mean, n_rows, n_cols, BLOCK=1)
        return out
