import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_eq_masked_fill_kernel(x_ptr, out_ptr, n_elements, mask_value, fill_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.sqrt(x)
    eq = x == mask_value
    result = tl.where(eq, fill_value, x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, mask_value, fill_value):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.mask_value = mask_value
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sqrt_eq_masked_fill_kernel[grid](
            x, out, n_elements, self.mask_value, self.fill_value,
            BLOCK=BLOCK,
        )
        return out
