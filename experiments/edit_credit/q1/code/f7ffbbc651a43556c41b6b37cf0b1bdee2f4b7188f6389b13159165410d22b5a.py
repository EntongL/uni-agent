import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    e = tl.exp(x)
    # tanh(e) = (exp(2e)-1)/(exp(2e)+1), no cancellation in fp32 for e>0.
    t2 = tl.exp(2.0 * e)
    big = (t2 - 1.0) / (t2 + 1.0)
    small = 1.0 - 2.0 / (t2 + 1.0)
    y = tl.where(e >= 1.0, big, small)
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
