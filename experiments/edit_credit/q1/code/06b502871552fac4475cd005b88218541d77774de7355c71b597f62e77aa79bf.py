import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, num_classes, height, width,
                                 BLOCK_HW: tl.constexpr):
    batch = tl.program_id(0)
    # x layout: (batch, num_classes, height, width)
    # For this batch, compute tanh over all elements, find argmax over dim=1
    # x[batch, c, h, w] for c in [0, num_classes), h*w = height*width
    hw = height * width
    # Load all classes for this batch: num_classes x hw
    # We process in tiles over hw
    best_val = -2.0  # tanh output is in [-1, 1]
    best_class = 0
    for c in range(num_classes):
        # Load this class's hw values
        base = (batch * num_classes + c) * hw
        # Process in tiles of BLOCK_HW
        c_max = -2.0
        for hw_offset in range(0, hw, BLOCK_HW):
            idx = hw_offset + tl.arange(0, BLOCK_HW)
            mask = idx < hw
            vals = tl.load(x_ptr + base + idx, mask=mask, other=-2.0)
            # tanh
            t = tl.math.tanh(vals)
            c_max = tl.maximum(c_max, tl.max(t))
        if c_max > best_val:
            best_val = c_max
            best_class = c
    # Write one_hot: out[batch, num_classes]
    out_base = batch * num_classes
    for c in range(num_classes):
        val = 1 if c == best_class else 0
        tl.store(out_ptr + out_base + c, val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, num_classes), device=x.device, dtype=torch.int64)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            BLOCK_HW=256,
        )
        return out
