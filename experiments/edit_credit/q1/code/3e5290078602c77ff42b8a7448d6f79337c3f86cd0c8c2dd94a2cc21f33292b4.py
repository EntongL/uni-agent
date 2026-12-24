import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    vals = tl.load(x_ptr + pid * n_cols + offs, mask=mask)
    valid = mask & ~tl.isnan(vals)
    vals = tl.where(valid, vals, 0.0)
    total = tl.sum(vals, 0)
    tl.store(out_ptr + pid, total)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n_cols = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _nansum_kernel[(x.shape[0],)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
