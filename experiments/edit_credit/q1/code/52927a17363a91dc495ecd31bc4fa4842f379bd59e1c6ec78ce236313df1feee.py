import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(x, out, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row, masking out NaNs
    cols_off = tl.arange(0, BLOCK)
    mask = cols_off < cols
    vals = tl.load(x + row * cols + cols_off, mask=mask, other=0.0)
    # nansum: treat NaN as 0
    vals = tl.where(tl.isnan(vals), 0.0, vals)
    result = tl.sum(vals, axis=0)
    tl.store(out + row, result)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        rows, cols = x.shape
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(cols)
        _reshape_nansum_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out
