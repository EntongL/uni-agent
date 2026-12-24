import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_fused_kernel(X_ptr, Y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    r = tl.maximum(x, 0.0)
    e2 = tl.exp(2.0 * r)
    tanh_r = (e2 - 1.0) / (e2 + 1.0)
    tl.store(Y_ptr + offsets, tanh_r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _relu_tanh_fused_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
