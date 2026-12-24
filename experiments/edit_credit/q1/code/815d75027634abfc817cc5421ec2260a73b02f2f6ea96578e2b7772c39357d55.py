import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(x_ptr, out_ptr, input_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # x is (batch_size, input_size), reshape to (batch_size, -1) keeps same layout
    # nansum along dim=1: sum over input_size elements, ignoring NaNs
    cols = tl.arange(0, BLOCK)
    mask = cols < input_size
    vals = tl.load(x_ptr + row * input_size + cols, mask=mask, other=0.0)
    # nansum: replace NaN with 0 before summing
    vals = tl.where(tl.isnan(vals), 0.0, vals)
    result = tl.sum(vals, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        input_size = x.shape[1]
        BLOCK = triton.next_power_of_2(input_size)
        _reshape_nansum_kernel[(x.shape[0],)](x, out, input_size, BLOCK=BLOCK)
        return out
