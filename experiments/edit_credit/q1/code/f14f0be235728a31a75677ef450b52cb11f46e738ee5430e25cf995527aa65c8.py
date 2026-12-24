import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_max_ones_kernel(x_ptr, out_ptr, num_classes, height, width,
                             total_positions, BLOCK: tl.constexpr):
    # Tensor shape: (batch, num_classes, height, width)
    # Strides: (num_classes*height*width, height*width, width, 1)
    # Softmax over dim=1 (num_classes), stride = height*width
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for pos in range(pid, total_positions, num_progs):
        b = pos // (height * width)
        hw = pos % (height * width)
        h = hw // width
        w = hw % width

        # Base offset for this (b, h, w) position, class=0
        base = b * num_classes * height * width + h * width + w
        class_stride = height * width
        offs = tl.arange(0, BLOCK)
        mask = offs < num_classes
        x = tl.load(x_ptr + base + offs * class_stride, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp = tl.exp(x - x_max)
        denom = tl.sum(exp, axis=0)
        softmax = exp / denom
        result = tl.maximum(softmax, 1.0)
        tl.store(out_ptr + base + offs * class_stride, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, num_classes, height, width = x.shape
        total_positions = batch_size * height * width
        BLOCK = 16
        grid = (256,)
        _softmax_max_ones_kernel[grid](
            x, out, num_classes, height, width, total_positions, BLOCK=BLOCK,
        )
        return out
