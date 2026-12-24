import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_sigmoid_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    data = tl.load(x_ptr + offs)
    s = tl.where(data > 0, 1.0, tl.where(data < 0, -1.0, 0.0))
    result = tl.sigmoid(s)
    tl.store(out_ptr + offs, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (1,)
        _sign_sigmoid_kernel[grid](x, out, BLOCK_SIZE=16)
        return out
