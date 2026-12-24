import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_expm1_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # ReLU
    x = tl.maximum(x, 0.0)
    # expm1(x) = exp(x) - 1
    y = tl.exp(x) - 1.0
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_expm1_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
