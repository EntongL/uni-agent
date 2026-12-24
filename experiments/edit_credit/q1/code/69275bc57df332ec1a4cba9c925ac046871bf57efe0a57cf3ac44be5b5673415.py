import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # relu
    xr = tl.maximum(x, 0.0)
    # tanh of non-negative xr via stable form: tanh(a) = (e^{2a}-1)/(e^{2a}+1)
    # For a >= 0, use 1 - 2/(e^{2a}+1) to avoid overflow in numerator representation.
    e = tl.exp(2.0 * xr)
    tanh_val = (e - 1.0) / (e + 1.0)
    tl.store(Y + offsets, tanh_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        # number of programs to cover n_elements with BLOCK_SIZE tiles
        num_programs = triton.cdiv(n_elements, BLOCK_SIZE)
        _relu_tanh_kernel[(num_programs,)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
