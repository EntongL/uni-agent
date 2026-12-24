import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, num_classes, height, width,
                                 BLOCK_N: tl.constexpr):
    # Each program handles one (batch, h, w) position
    # x layout: (batch, num_classes, height, width)
    # out layout: (batch, height, width, num_classes)
    bw_id = tl.program_id(0)
    w = bw_id % width
    hw = bw_id // width
    h = hw % height
    batch = hw // height

    # Load all num_classes values for this (batch, h, w) position
    # x[batch, c, h, w] is at offset: ((batch * num_classes + c) * height + h) * width + w
    # For c in [0, num_classes): offset = batch*num_classes*height*width + c*height*width + h*width + w
    # These are strided by height*width
    c_indices = tl.arange(0, BLOCK_N)
    mask = c_indices < num_classes
    offsets = (batch * num_classes + c_indices) * height * width + h * width + w
    vals = tl.load(x_ptr + offsets, mask=mask, other=-2.0)
    t = tl.math.tanh(vals)
    # Find argmax
    best_val = tl.max(t)
    best_class = tl.argmax(t, axis=0)

    # Write one_hot to out[batch, h, w, :]
    out_offset = bw_id * num_classes
    out_indices = tl.arange(0, BLOCK_N)
    out_mask = out_indices < num_classes
    result = tl.where(out_indices == best_class, 1, 0)
    tl.store(out_ptr + out_offset + out_indices, result, mask=out_mask)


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
            BLOCK_N=16,
        )
        return out
