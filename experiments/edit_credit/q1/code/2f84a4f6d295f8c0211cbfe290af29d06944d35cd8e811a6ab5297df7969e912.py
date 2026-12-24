import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_flat_kernel(x_flat_ptr, out_ptr, num_classes, BLOCK_C: tl.constexpr):
    # One program per flattened input row `row`.
    # out is C-contiguous with shape input_shape + (num_classes,), so the
    # num_classes block for row r sits at flat offset r * num_classes.
    row = tl.program_id(0)
    val = tl.load(x_flat_ptr + row)  # int32 class index for this row
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < num_classes
    res = (offs_c == val.to(tl.int32))  # bool one-hot over classes
    out_off = row * num_classes + offs_c
    tl.store(out_ptr + out_off, res.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.input_shape = tuple(int(s) for s in input_shape)
        self.num_classes = int(num_classes)

    def forward(self, x):
        x = torch.reshape(x, self.input_shape)
        xf = x.contiguous().reshape(-1)
        N = xf.numel()
        out_shape = self.input_shape + (self.num_classes,)
        out = torch.empty(out_shape, device=x.device, dtype=torch.int64)
        BLOCK_C = triton.next_power_of_2(max(1, self.num_classes))
        _one_hot_flat_kernel[(N,)](xf, out, self.num_classes, BLOCK_C=BLOCK_C)
        return out
