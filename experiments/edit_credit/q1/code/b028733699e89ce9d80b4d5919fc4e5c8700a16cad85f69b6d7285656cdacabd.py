import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    min_value,
    max_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    val = tl.load(x_ptr + offs, mask=mask)
    c = tl.clamp(val, min_value, max_value)
    tl.store(out_ptr + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _split_clamp_cat_kernel[grid](
            x,
            out,
            n,
            self.min_value,
            self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
