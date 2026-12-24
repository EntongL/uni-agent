import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_eq_masked_fill_kernel(x_ptr, out_ptr, n_elements,
                                mask_value, fill_value,
                                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    sx = tl.sqrt(x)
    result = tl.where(sx == mask_value, fill_value, sx)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, mask_value, fill_value):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.mask_value = mask_value
        self.fill_value = fill_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sqrt_eq_masked_fill_kernel[grid](
            x, out, n_elements,
            self.mask_value, self.fill_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
