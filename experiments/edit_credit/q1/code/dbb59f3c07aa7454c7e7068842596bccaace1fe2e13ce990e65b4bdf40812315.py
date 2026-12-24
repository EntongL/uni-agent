import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols_off = tl.arange(0, BLOCK)
    mask = cols_off < cols
    vals = tl.load(x_ptr + row * cols + cols_off, mask=mask, other=0.0)
    # nansum: treat NaN as 0
    vals = tl.where(tl.isnan(vals), 0.0, vals)
    total = tl.sum(vals, axis=0)
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        rows, cols = x.shape
        out = torch.empty(rows, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(cols)
        _nansum_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out
