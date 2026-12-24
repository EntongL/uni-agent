import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(x_ptr, out_ptr, total, new_shape, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # number of elements per reshaped row
    per_row = total // new_shape
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < per_row
    vals = tl.load(x_ptr + pid * per_row + offs, mask=mask)
    valid = mask & (vals == vals)
    vals = tl.where(valid, vals, 0.0)
    total_sum = tl.sum(vals, 0)
    tl.store(out_ptr + pid, total_sum)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        shape = self.new_shape
        if len(shape) == 2:
            new_shape = shape[0]
        elif len(shape) == 1:
            new_shape = shape[0]
        else:
            new_shape = shape[0]
        total = x.numel()
        per_row = total // new_shape
        out = torch.empty(new_shape, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(per_row)
        _reshape_nansum_kernel[(new_shape,)](x, out, total, new_shape, BLOCK_SIZE=BLOCK_SIZE)
        return out
