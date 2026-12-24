import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_flat_kernel(x_flat_ptr, out_ptr, num_classes, BLOCK_C: tl.constexpr):
    # One program per logical input row `row`; rows enumerate prod(input_shape)
    # in C order. out is C-contiguous with shape input_shape + (num_classes,),
    # so row r's num_classes block sits at flat offset r * num_classes.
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
        # Fold the reference reshape into kernel indexing: x arrives contiguous
        # already laid out as input_shape, so its linear memory IS the C-order
        # row enumeration. Allocate out at the final logical shape directly.
        self._out_shape = tuple(int(s) for s in input_shape) + (int(num_classes),)
        self.num_classes = int(num_classes)

    def forward(self, x):
        NC = self.num_classes
        xf = x  # contiguous; element k == C-order flat row k of input_shape
        out = torch.empty(self._out_shape, device=x.device, dtype=torch.int64)
        BLOCK_C = triton.next_power_of_2(NC)
        _one_hot_flat_kernel[(xf.numel(),)](xf, out, NC, BLOCK_C=BLOCK_C)
        return out
