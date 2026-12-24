import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_split_cat_kernel(x_ptr, out_ptr, min_val, max_val, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.clamp(x, min_val, max_val)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _clamp_split_cat_kernel[grid](x, out, self.min_value, self.max_value, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
