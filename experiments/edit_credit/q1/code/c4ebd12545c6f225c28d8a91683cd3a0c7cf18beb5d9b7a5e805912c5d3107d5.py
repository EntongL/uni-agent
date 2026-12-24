import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row, replace NaN with 0, sum
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for off in range(0, cols, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < cols
        vals = tl.load(x_ptr + row * cols + idx, mask=mask, other=0.0)
        # replace NaN with 0
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        total += tl.sum(vals)
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        rows, cols = x.shape
        out = torch.empty(rows, device=x.device, dtype=x.dtype)
        _nansum_kernel[(rows,)](x, out, cols, BLOCK=256)
        return out
