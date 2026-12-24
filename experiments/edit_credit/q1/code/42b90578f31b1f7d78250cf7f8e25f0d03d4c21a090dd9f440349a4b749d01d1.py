import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_relu_kernel(X, Out, add_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = x + add_value
    x = tl.maximum(x, 0.0)
    tl.store(Out + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, add_value):
        super().__init__()
        self.add_value = add_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_relu_kernel[grid](x, out, self.add_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
