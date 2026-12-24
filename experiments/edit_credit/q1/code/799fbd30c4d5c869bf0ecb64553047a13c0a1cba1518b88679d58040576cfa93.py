import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_relu_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    y = tl.where(y >= 0, y, 0.0)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _tanh_relu_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
