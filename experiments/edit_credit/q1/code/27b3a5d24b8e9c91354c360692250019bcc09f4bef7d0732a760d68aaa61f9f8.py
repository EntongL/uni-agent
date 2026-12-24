import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(x_ptr, out_ptr, NUM_CLASSES: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total
    vals = tl.load(x_ptr + offs, mask=mask)
    for c in tl.static_range(NUM_CLASSES):
        out_off = offs * NUM_CLASSES + c
        tl.store(out_ptr + out_off, (vals == c).to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        total = x.numel()
        out = torch.empty(tuple(self.input_shape) + (self.num_classes,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _one_hot_kernel[grid](x, out, NUM_CLASSES=self.num_classes, BLOCK_SIZE=BLOCK_SIZE)
        return out
