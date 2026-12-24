import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def l2norm_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    # One program handles one row (one normalization unit along dim=1).
    row = tl.program_id(0)
    x_row = x_ptr + row * n_cols
    out_row = out_ptr + row * n_cols

    # Pass 1: compute the L2 norm of the row.
    ss = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        v = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        ss += v * v
    norm = tl.sqrt(tl.sum(ss, axis=0))
    norm = tl.where(norm == 0.0, 1.0, norm)

    # Pass 2: normalize and store.
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        v = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        y = v / norm
        tl.store(out_row + offs, y.to(out_row.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.numel() // n_rows
        grid = (n_rows,)
        l2norm_kernel[grid](x, out, n_cols, BLOCK_SIZE=1024)
        return out
