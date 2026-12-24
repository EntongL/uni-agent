import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_eq_masked_fill_kernel(X, Y, mask_value, fill_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xs = tl.sqrt(x)
    is_mask = xs == mask_value
    out = tl.where(is_mask, fill_value, xs)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, mask_value, fill_value):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.mask_value = mask_value
        self.fill_value = fill_value

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sqrt_eq_masked_fill_kernel[grid](
            x, y, self.mask_value, self.fill_value, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
