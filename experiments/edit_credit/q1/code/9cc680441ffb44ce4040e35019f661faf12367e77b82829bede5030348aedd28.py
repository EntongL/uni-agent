import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(x_ptr, y_ptr, numel, min_value, max_value,
                            BLOCK_SIZE: tl.constexpr):
    # split(dim=input_size) -> clamp each chunk -> cat(dim=input_size) is
    # elementwise clamp with shape/order preserved, so flatten and clamp.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask)
    vals = tl.maximum(vals, min_value)
    vals = tl.minimum(vals, max_value)
    tl.store(y_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _split_clamp_cat_kernel[(grid)](x, out, numel,
                                        self.min_value, self.max_value,
                                        BLOCK_SIZE=BLOCK_SIZE)
        return out
