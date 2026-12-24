import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_tanh_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    a = tl.abs(x)
    e = tl.exp(2.0 * a)
    y = (e - 1.0) / (e + 1.0)
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _abs_tanh_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
