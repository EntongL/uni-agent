import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_where_reLU_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.math.tanh(x)
    out = tl.where(y >= 0, y, 0.0)
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_where_reLU_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
