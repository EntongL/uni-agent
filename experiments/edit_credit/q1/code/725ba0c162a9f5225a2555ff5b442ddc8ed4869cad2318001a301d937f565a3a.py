import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr, batch_size, num_classes, height, width):
    idx = tl.program_id(0)
    w_idx = idx % width
    h_idx = (idx // width) % height
    b_idx = idx // (width * height)

    # x shape: [batch_size, num_classes, height, width]
    # load all num_classes values for this (b, h, w)
    cols = tl.arange(0, 16)
    vals = tl.load(x_ptr + b_idx * num_classes * height * width + cols * height * width + h_idx * width + w_idx, mask=cols < num_classes, other=-float('inf'))
    vals = tl.math.tanh(vals)
    max_idx = tl.argmax(vals, 0)

    # write one-hot
    out_idx = ((b_idx * height + h_idx) * width + w_idx) * num_classes
    one_hot = (cols == max_idx).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + out_idx + cols, one_hot, mask=cols < num_classes)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size, nc, height, width = x.shape
        out = torch.empty((batch_size, height, width, self.num_classes), device=x.device, dtype=torch.int64)
        total = batch_size * height * width
        _tanh_one_hot_kernel[total,](x, out, batch_size, self.num_classes, height, width)
        return out
