import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def l1norm_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    # Each program normalizes one row (dim axis = axis 1).
    row = tl.program_id(0)
    row_base = x_ptr + row * n_cols
    out_base = out_ptr + row * n_cols

    # Pass 1: compute mean(|x|) over the row.
    total = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        vals = tl.load(row_base + offs, mask=mask, other=0.0)
        total += tl.sum(tl.abs(vals), axis=0)
    mean_abs = total / n_cols

    # Pass 2: divide.
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        vals = tl.load(row_base + offs, mask=mask, other=0.0)
        out = vals / mean_abs
        tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_rows, n_cols = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        grid = (n_rows,)
        l1norm_kernel[grid](x, out, n_cols, BLOCK_SIZE=4096)
        return out
