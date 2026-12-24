import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, num_classes, height, width,
                                 BLOCK_HW: tl.constexpr):
    # Each program handles one (batch, h, w) position
    # x layout: (batch, num_classes, height, width)
    # out layout: (batch, height, width, num_classes)
    bw_id = tl.program_id(0)
    # Total positions: batch * height * width
    # We need to map bw_id to (batch, h, w)
    # But grid is batch*height*width, so:
    w = bw_id % width
    hw = bw_id // width
    h = hw % height
    batch = hw // height

    # For this (batch, h, w), find argmax over num_classes of tanh(x[batch, c, h, w])
    # x[batch, c, h, w] is at offset: ((batch * num_classes + c) * height + h) * width + w
    best_val = -2.0
    best_class = 0
    for c in range(num_classes):
        offset = ((batch * num_classes + c) * height + h) * width + w
        val = tl.load(x_ptr + offset)
        t = tl.math.tanh(val)
        if t > best_val:
            best_val = t
            best_class = c

    # Write one_hot to out[batch, h, w, :]
    out_offset = (bw_id * num_classes)
    for c in range(num_classes):
        val = 1 if c == best_class else 0
        tl.store(out_ptr + out_offset + c, val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, height, width, num_classes), device=x.device, dtype=torch.int64)
        grid = (batch_size * height * width,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            BLOCK_HW=32,
        )
        return out
