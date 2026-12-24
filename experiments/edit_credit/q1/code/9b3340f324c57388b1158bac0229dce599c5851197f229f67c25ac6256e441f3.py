import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.abs(x)
    e = tl.exp(2.0 * x)
    x = 1.0 - 2.0 / (e + 1.0)
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
