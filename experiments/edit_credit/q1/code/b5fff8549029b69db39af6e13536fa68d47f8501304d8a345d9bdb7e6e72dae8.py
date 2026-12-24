import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(x_ptr, out_ptr,
                            total,
                            min_value, max_value,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    vals = tl.load(x_ptr + offs, mask=mask)
    vals = tl.clamp(vals, min_value, max_value)
    tl.store(out_ptr + offs, vals, mask=mask)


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
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _split_clamp_cat_kernel[grid](
            x, out, total,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
