import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    ex = tl.exp(x)
    two = tl.exp(2.0 * ex)
    x = (two - 1.0) / (two + 1.0)
    tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
