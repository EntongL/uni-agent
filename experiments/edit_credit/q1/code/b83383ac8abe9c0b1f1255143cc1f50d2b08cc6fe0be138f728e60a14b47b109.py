import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_eq_masked_fill_kernel(x_ptr, out_ptr, n_elements,
                               mul_factor, masked_fill_value,
                               BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    x = x * mul_factor
    mask_eq = x == masked_fill_value
    x = tl.where(mask_eq, 0.0, x)
    tl.store(out_ptr + block_index, x, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, mul_factor, masked_fill_value):
        super().__init__()
        self.mul_factor = mul_factor
        self.masked_fill_value = masked_fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mul_eq_masked_fill_kernel[grid](x, out, n_elements,
                                         self.mul_factor, self.masked_fill_value,
                                         BLOCK_SIZE=BLOCK_SIZE)
        return out
