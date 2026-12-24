import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_log_kernel(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    x_ptr = x
    indices = block_offset + tl.arange(0, BLOCK_SIZE)
    mask = indices < n_elements
    vals = tl.load(x_ptr + indices, mask=mask)
    tl.store(out + indices, -tl.log(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_log_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
