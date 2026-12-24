import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_relu_kernel(X, Y, add_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = x + add_value
    y = tl.maximum(y, 0.0)
    tl.store(Y + offs, y)


class ModelNew(nn.Module):
    def __init__(self, input_size, add_value):
        super().__init__()
        self.input_size = input_size
        self.add_value = add_value

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _add_relu_kernel[grid](x, y, self.add_value, BLOCK_SIZE=BLOCK_SIZE)
        return y
