import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    ex = tl.exp(x)
    emx = tl.exp(-x)
    # tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    t = (ex - emx) / (ex + emx)
    # sigmoid(t) = 1 / (1 + e^-t)
    out = 1.0 / (1.0 + tl.exp(-t))
    tl.store(y_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_sigmoid_kernel[(grid,)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
