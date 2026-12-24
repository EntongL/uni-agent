import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr,
                  min_val: tl.constexpr, max_val: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    step = num_progs * BLOCK_SIZE
    arange = tl.arange(0, BLOCK_SIZE)
    while base < total:
        offs = base + arange
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        y = tl.minimum(tl.maximum(x, min_val), max_val)
        tl.store(Y + offs, y, mask=mask)
        base += step


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        total = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _clamp_kernel[grid](x, y, total, BLOCK_SIZE=BLOCK_SIZE,
                            min_val=self.min_value, max_val=self.max_value)
        return y
