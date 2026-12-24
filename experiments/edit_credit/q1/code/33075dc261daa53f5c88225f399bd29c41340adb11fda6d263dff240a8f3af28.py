import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row, masking out NaNs
    cols_mask = tl.arange(0, BLOCK) < cols
    vals = tl.load(x_ptr + row * cols + tl.arange(0, BLOCK), mask=cols_mask, other=0.0)
    # replace NaN with 0 for nansum semantics
    vals = tl.where(tl.isnan(vals), 0.0, vals)
    result = tl.sum(vals, axis=0)
    tl.store(out_ptr + row, result)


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
