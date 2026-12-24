import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minimum_silu_kernel(x1_ptr, x2_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = offset + tl.arange(0, BLOCK_SIZE) < n_elements
    a = tl.load(x1_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    b = tl.load(x2_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    x = tl.minimum(a, b)
    y = x * tl.sigmoid(x)
    tl.store(out_ptr + offset + tl.arange(0, BLOCK_SIZE), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        out = torch.empty_like(x1)
        n_elements = x1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _minimum_silu_kernel[grid](x1, x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
