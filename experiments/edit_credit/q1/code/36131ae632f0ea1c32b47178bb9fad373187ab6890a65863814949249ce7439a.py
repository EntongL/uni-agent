import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_masked_fill_kernel(X_ptr, Y_ptr, MASK_VALUE, FILL_VALUE, n_elements,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    c = tl.cos(x)
    eq = (c == MASK_VALUE)
    result = tl.where(eq, FILL_VALUE, c)
    tl.store(Y_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        mask_value = float(self.mask_value)
        x_orig = x
        n_elements = x_orig.numel()
        y = torch.empty_like(x_orig)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_eq_masked_fill_kernel[grid](
            x_orig, y, mask_value, 0.0, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
