import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_masked_fill_kernel(x_ptr, out_ptr, mask_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    cx = tl.cos(x)
    eq_mask = (cx == mask_value)
    result = tl.where(eq_mask, 0.0, cx)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_eq_masked_fill_kernel[grid](x, out, self.mask_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
