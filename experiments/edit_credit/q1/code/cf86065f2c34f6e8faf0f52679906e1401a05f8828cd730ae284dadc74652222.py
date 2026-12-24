import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_lt_kernel(x_ptr, out_ptr, threshold1, threshold2, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    ge_mask = x >= threshold1
    lt_mask = x < threshold2
    result = x * ge_mask.to(x.dtype) * lt_mask.to(x.dtype)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_lt_kernel[grid](x, out, self.threshold1, self.threshold2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
