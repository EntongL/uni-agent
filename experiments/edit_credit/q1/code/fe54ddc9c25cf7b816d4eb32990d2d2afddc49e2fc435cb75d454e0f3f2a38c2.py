import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # softplus(x) = log(1 + exp(x))  numerically stable branch form
    pos = x >= 0
    # for x>=0: x + log(1+exp(-x)); for x<0: log(1+exp(x))
    sp = tl.where(pos, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))

    x1 = tl.minimum(sp, 1.0)
    x2 = x1 * 0.5
    x3 = tl.minimum(x2, 1.0)
    x4 = x3 * 2.0
    tl.store(y_ptr + offsets, x4, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_min_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
