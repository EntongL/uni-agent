import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_relu_kernel(x_ptr, out_ptr, n_elements, add_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = offset + tl.arange(0, BLOCK_SIZE) < n_elements
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    result = tl.maximum(x + add_value, 0.0)
    tl.store(out_ptr + offset + tl.arange(0, BLOCK_SIZE), result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, add_value):
        super().__init__()
        self.add_value = add_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_relu_kernel[grid](x, out, n_elements, self.add_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
