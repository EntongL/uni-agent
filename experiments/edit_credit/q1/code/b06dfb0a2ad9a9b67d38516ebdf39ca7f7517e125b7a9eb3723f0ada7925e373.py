import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.log(1.0 + x)
    x = tl.cos(x)
    tl.store(y_ptr + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log1p_cos_kernel[grid](x_flat, y_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
