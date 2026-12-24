import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(x_ptr, out_ptr, num_classes, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total
    vals = tl.load(x_ptr + offs, mask=mask)
    for c in range(num_classes):
        out_off = offs * num_classes + c
        tl.store(out_ptr + out_off, (vals == c).to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        in_shape = torch.Size(self.input_shape)
        total = 1
        for d in in_shape:
            total *= d
        out = torch.empty(tuple(in_shape) + (self.num_classes,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _one_hot_kernel[grid](x, out, self.num_classes, BLOCK_SIZE=BLOCK_SIZE)
        return out
